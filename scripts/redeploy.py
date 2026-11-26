"""Restore a Sakura-HDM run on a fresh DTK 26.04 / Python 3.11 host."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from typing import Protocol, Sequence


class RemoteFile(Protocol):
    @property
    def path(self) -> str: ...

    @property
    def size(self) -> int: ...


class Hub(Protocol):
    def get_repo(self, repo_id: str, repo_type: str) -> object: ...
    def list_repo_files(self, repo_id: str, repo_type: str, *, recursive: bool) -> Sequence[RemoteFile]: ...
    def download_file(self, repo_id: str, repo_type: str, file_path: str, *, local_dir: Path,
                      revision: str | None, file_size: int | None) -> Path: ...
    def download_repo(self, repo_id: str, repo_type: str, *, local_dir: Path, revision: str | None,
                      max_workers: int) -> Path: ...


MODELS = (
    'models/Mage-Flow-VAE/diffusion_pytorch_model.safetensors',
    'models/HDM-xut-340M-anime/model_index.json',
    'models/HDM-xut-340M-anime/transformer/config.json',
    'models/HDM-xut-340M-anime/transformer/diffusion_pytorch_model.safetensors',
)
ARCHIVES: dict[str, tuple[str, ...]] = {
    'data-mix-inventory.tar.gz': ('combined.json', 'inventory'),
    'deps-src.tar.gz': ('SakuraMoon', 'Sakuradatasetservice'),
    'env-dtk2604-py311.tar.gz': ('.venv', 'tmp/perf/triton33', 'tmp/perf/wheels'),
    'kernel-cache-gfx936.tar.gz': ('triton33-cache', 'inductor33'),
}
VENV_LINKS = {'.venv/lib64': 'lib', '.venv/bin/python': 'python3', '.venv/bin/python3.11': 'python3'}
SDS_FILES = {'data.sock.queue.json', 'data.sock.queue.ack.log'}
CHECKPOINT_FILES = {'trainable.safetensors', 'trainer.pt'}
QWEN_REPO = 'Qwen/Qwen3.5-2B'
QWEN_WEIGHTS = 'model.safetensors-00001-of-00001.safetensors'


@dataclass(frozen=True)
class Asset:
    size: int
    sha256: str


@dataclass(frozen=True)
class Bootstrap:
    files: dict[str, Asset]
    qwen_model_id: str
    qwen_revision: str


@dataclass(frozen=True)
class Options:
    workspace: Path
    repo: str
    prefix: str
    qwen: str
    skip_env: bool
    skip_kernel_cache: bool


class RestoreError(RuntimeError):
    pass


def safe_relative(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    forbidden = {'.git', '__pycache__', '.netrc', '.npmrc', '.pypirc', 'credentials', 'secrets', 'id_rsa', 'id_ed25519', 'hosts.yml'}
    if (not path.parts or path.is_absolute() or raw != path.as_posix() or '\\' in raw or ':' in raw
            or any(part in forbidden or part == '..' or '.env' in part
                   or part.endswith(('.sock', '.lock', '.pid', '.pem', '.key', '.p12'))
                   for part in (p.lower() for p in path.parts))):
        raise RestoreError('Unsafe repository or archive path')
    return path


def bootstrap_from(data: object) -> Bootstrap:
    if not isinstance(data, dict) or data.get('schema_version') != 1:
        raise RestoreError('Unsupported bootstrap manifest')
    raw = data.get('files')
    model, revision = data.get('qwen_model_id'), data.get('qwen_revision')
    if (not isinstance(raw, dict) or raw.keys() != set(MODELS) | ARCHIVES.keys()
            or model != QWEN_REPO or not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision)):
        raise RestoreError('Incomplete bootstrap manifest')
    files: dict[str, Asset] = {}
    for name in (*MODELS, *ARCHIVES):
        entry = raw[name]
        if not isinstance(entry, dict):
            raise RestoreError('Invalid bootstrap asset')
        size, digest = entry.get('size'), entry.get('sha256')
        if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise RestoreError('Invalid bootstrap asset metadata')
        files[name] = Asset(size, digest)
    return Bootstrap(files, model, revision)


def checkpoint_from(data: object, prefix: str) -> str:
    if not isinstance(data, dict) or data.get('repo_prefix') != prefix:
        raise RestoreError('Run pointer does not match the requested prefix')
    latest = data.get('latest_checkpoint')
    start = f'{prefix}/checkpoints/'
    if not isinstance(latest, str) or not latest.startswith(start):
        raise RestoreError('Run pointer has no verified checkpoint')
    name = latest[len(start):]
    steps = data.get('verified_checkpoints')
    step = data.get('latest_step')
    if (not re.fullmatch(r'step-[0-9]+', name) or not isinstance(steps, list) or name not in steps
            or type(step) is not int or int(name[5:]) != step):
        raise RestoreError('Invalid verified checkpoint pointer')
    return name


def check_destination(root: Path, relative: PurePosixPath) -> Path:
    dest = root / relative
    for parent in (dest, *dest.parents):
        if parent == root.parent:
            break
        if parent.is_symlink():
            raise RestoreError('Refusing to write through a symbolic link')
    return dest


def extract_archive(archive: Path, root: Path, prefixes: tuple[str, ...], env: bool) -> None:
    with tarfile.open(archive, 'r:gz') as bundle:
        for item in bundle:
            relative = safe_relative(item.name.rstrip('/'))
            name = relative.as_posix()
            if not any(name == p or name.startswith(p + '/') for p in prefixes):
                raise RestoreError('Unexpected bootstrap archive entry')
            if item.issym() and env and VENV_LINKS.get(name) == item.linkname:
                dest = root / relative
                check_destination(root, relative.parent)
                if dest.is_symlink() and dest.readlink() == Path(item.linkname):
                    continue
                if dest.exists() or dest.is_symlink():
                    raise RestoreError('Existing venv link has a different target')
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(item.linkname)
                continue
            dest = check_destination(root, relative)
            if item.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if item.islnk():
                source = check_destination(root, safe_relative(item.linkname))
                if not any(item.linkname.startswith(p + '/') for p in prefixes) or not source.is_file():
                    raise RestoreError('Invalid bootstrap hard link')
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.link(source, dest)
                elif not dest.samefile(source):
                    raise RestoreError('Conflicting bootstrap hard link')
                continue
            if not item.isfile():
                raise RestoreError('Unexpected archive file type')
            handle = bundle.extractfile(item)
            if handle is None:
                raise RestoreError('Could not read archive member')
            dest.parent.mkdir(parents=True, exist_ok=True)
            with handle, tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    shutil.copyfileobj(handle, out)
                    out.close()
                    temp.chmod(0o644 | (item.mode & 0o111))
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)


def fix_venv(project: Path, workspace: Path) -> None:
    venv = project / '.venv'
    site = venv / 'lib/python3.11/site-packages'
    if not site.is_dir():
        raise RestoreError('Restored environment has no Python 3.11 site-packages')
    interpreter = Path(sys._base_executable).resolve()
    if sys.version_info[:2] != (3, 11):
        raise RestoreError('Run redeploy with the target DTK Python 3.11 interpreter')
    home = venv / 'bin/python3'
    if home.is_symlink():
        home.unlink()
    elif home.exists() and not home.samefile(interpreter):
        raise RestoreError('Unexpected venv Python entry')
    if not home.exists():
        home.symlink_to(interpreter)
    cfg = venv / 'pyvenv.cfg'
    current = cfg.read_text(encoding='utf-8')
    current = re.sub(r'(?m)^home\s*=.*$', f'home = {interpreter.parent}', current)
    current = re.sub(r'(?m)^executable\s*=.*$', f'executable = {interpreter}', current)
    current = re.sub(r'(?m)^command\s*=.*\n?', '', current)
    cfg.write_text(current, encoding='utf-8')
    roots = (project / 'tmp/perf/triton33', workspace / 'SakuraMoon/src', workspace / 'Sakuradatasetservice/src')
    (site / 'dtk_extras.pth').write_text(''.join(f'{path}\n' for path in roots), encoding='utf-8')
    for pth in site.glob('__editable__*.pth'):
        lines = pth.read_text(encoding='utf-8').splitlines()
        if any(line.startswith('/workspace/') for line in lines):
            mapped = [workspace / Path(line).relative_to('/workspace') for line in lines if line.startswith('/workspace/')]
            pth.write_text(''.join(f'{line}\n' for line in lines if not line.startswith('/workspace/'))
                           + ''.join(f'{path}\n' for path in mapped if path.exists()), encoding='utf-8')
    for entry in (venv / 'bin').iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        with entry.open('rb') as inp:
            first = inp.readline(4096)
            if first.startswith(b'#!') and b'/sakura-hdm/.venv/bin/python' in first:
                rest = inp.read()
            else:
                continue
        entry.write_bytes(b'#!' + os.fsencode(venv / 'bin/python') + b'\n' + rest)


def download_to(api: Hub, repo: str, path: str, size: int | None, stage: Path) -> Path:
    safe_relative(path)
    dest = api.download_file(repo, 'model', path, local_dir=stage, revision=None, file_size=size)
    if not dest.is_file() or (size is not None and dest.stat().st_size != size):
        raise RestoreError(f'Download size does not match: {path}')
    return dest


def restore(api: Hub, opt: Options, project: Path, stage: Path) -> Path:
    api.get_repo(opt.repo, 'model')
    remote = {file.path: file.size for file in api.list_repo_files(opt.repo, 'model', recursive=True)}
    manifest_name, pointer_name = 'bootstrap/MANIFEST.json', f'{opt.prefix}/latest.json'
    manifest = bootstrap_from(json.loads(download_to(api, opt.repo, manifest_name, remote.get(manifest_name), stage).read_bytes()))
    pointer = json.loads(download_to(api, opt.repo, pointer_name, remote.get(pointer_name), stage).read_bytes())
    checkpoint = checkpoint_from(pointer, opt.prefix)
    for path, asset in manifest.files.items():
        if (opt.skip_env and path == 'env-dtk2604-py311.tar.gz') or (opt.skip_kernel_cache and path == 'kernel-cache-gfx936.tar.gz'):
            continue
        dst = check_destination(project, safe_relative(path))
        source = dst if path in MODELS and dst.is_file() and dst.stat().st_size == asset.size else None
        if source is not None:
            with source.open('rb') as file:
                if hashlib.file_digest(file, 'sha256').hexdigest() == asset.sha256:
                    continue
        source = download_to(api, opt.repo, f'bootstrap/{path}', asset.size, stage)
        with source.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != asset.sha256:
                raise RestoreError(f'Bootstrap hash mismatch: {path}')
        if path in MODELS:
            dst.parent.mkdir(parents=True, exist_ok=True)
            source.replace(dst)
        else:
            root = {'data-mix-inventory.tar.gz': project / 'tmp/data-mix', 'deps-src.tar.gz': opt.workspace,
                    'env-dtk2604-py311.tar.gz': project, 'kernel-cache-gfx936.tar.gz': project / 'tmp/perf'}[path]
            if root != project and root.is_relative_to(project):
                check_destination(project, PurePosixPath(root.relative_to(project).as_posix()))
            extract_archive(source, root, ARCHIVES[path], path == 'env-dtk2604-py311.tar.gz')
            source.unlink()
    qwen = project / 'models/Qwen3.5-2B'
    check_destination(project, PurePosixPath('models/Qwen3.5-2B'))
    revision = manifest.qwen_revision if opt.qwen == manifest.qwen_model_id else None
    model_marker = qwen / '.sakura-model.json'
    identity = {'repo_id': opt.qwen, 'revision': revision}
    tracked = not model_marker.is_symlink() and model_marker.is_file() and json.loads(model_marker.read_bytes()) == identity
    qwen_files = (QWEN_WEIGHTS, 'config.json', 'tokenizer.json')
    if not tracked or not all((qwen / file).is_file() for file in qwen_files):
        target = stage / 'qwen-model'
        api.download_repo(opt.qwen, 'model', local_dir=target, revision=revision, max_workers=4)
        if not all((target / file).is_file() for file in qwen_files):
            raise RestoreError('Qwen snapshot is missing model or tokenizer files')
        if qwen.exists():
            if any(qwen.iterdir()):
                raise RestoreError('Existing unverified Qwen directory; move it aside before restoring')
            qwen.rmdir()
        target.replace(qwen)
        model_marker.write_text(json.dumps(identity) + '\n', encoding='utf-8')
    if not opt.skip_env:
        fix_venv(project, opt.workspace)

    out = project / 'runs' / opt.prefix
    ckpt = f'checkpoints/{checkpoint}/'
    targets: dict[str, Path] = {}
    for name, size in remote.items():
        if not name.startswith(f'{opt.prefix}/'):
            continue
        rel = name[len(opt.prefix) + 1:]
        if rel.startswith('sds-state/') and rel.split('/', 1)[1] in SDS_FILES:
            targets[name] = project / 'tmp/data-mix/state-24-workers' / rel.split('/', 1)[1]
        elif size > 0 and (rel in {'config.yaml', 'metrics.jsonl', 'train.log'}
                or rel in {ckpt + file for file in CHECKPOINT_FILES}
                or re.fullmatch(r'samples/step-[0-9]+/grid\.png', rel)
                or rel.startswith('swanlab/')):
            targets[name] = check_destination(out, safe_relative(rel))
    if any(f'{opt.prefix}/{ckpt}{f}' not in targets for f in CHECKPOINT_FILES):
        raise RestoreError('Latest checkpoint is missing files in the remote listing')
    for name, dest in targets.items():
        check_destination(project, PurePosixPath(dest.relative_to(project).as_posix()))
        payload = download_to(api, opt.repo, name, remote[name], stage)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload.replace(dest)
    # An absent remote journal must not leave an old local same-cycle journal active.
    state = project / 'tmp/data-mix/state-24-workers'
    for name in ('data.sock.queue.ack.log', 'data.sock.queue.ack.compact'):
        if f'{opt.prefix}/sds-state/{name}' not in targets:
            safe = check_destination(project, PurePosixPath((state / name).relative_to(project).as_posix()))
            safe.unlink(missing_ok=True)
    return out / 'checkpoints' / checkpoint


def commands(opt: Options, project: Path, checkpoint: Path) -> list[str]:
    config = project / 'runs' / opt.prefix / 'config.yaml'
    cfg = shlex.quote((config if config.is_file() else project / 'configs/train_256_mage_xut.yaml').relative_to(project).as_posix())
    socket = 'tmp/data-mix/state-24-workers/data.sock'
    output = shlex.quote(f'runs/{opt.prefix}')
    return [f'cd {shlex.quote(str(project))}',
            f'.venv/bin/python -u -m scripts.sds_serve --project-root . --socket {socket} --cache-dir tmp/sds-cache '
            '--lookahead 512 --streams-per-shard 3',
            'PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256 '
            'TRITON_CACHE_DIR="$PWD/tmp/perf/triton33-cache" TORCHINDUCTOR_CACHE_DIR="$PWD/tmp/perf/inductor33" '
            '.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 -m scripts.train '
            f'--project-root . --config {cfg} --sds-socket {socket} --output-dir {output} '
            f'--resume {shlex.quote(checkpoint.relative_to(project).as_posix())}',
            f'.venv/bin/python -u -m scripts.ms_publish loop --project-root . --config {cfg} '
            f'--repo-id {shlex.quote(opt.repo)} --repo-prefix {shlex.quote(opt.prefix)} --sds-socket {socket} --output-dir {output}']


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-root', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--repo-prefix', required=True)
    parser.add_argument('--qwen-repo', default=QWEN_REPO)
    parser.add_argument('--token-env', default='MODELSCOPE_PUBLISH_TOKEN')
    parser.add_argument('--skip-env', action='store_true')
    parser.add_argument('--skip-kernel-cache', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[\w.-]+', args.repo_prefix) or args.repo_prefix in ('.', '..'):
        parser.error('repo prefix must be a single safe run name')
    token = os.environ.get(args.token_env, os.environ.get('MODELSCOPE_API_TOKEN', '')).strip()
    if not token:
        parser.error('Missing ModelScope access token in the environment')
    ws = args.workspace_root.resolve()
    opt = Options(ws, args.repo_id, args.repo_prefix, args.qwen_repo, args.skip_env, args.skip_kernel_cache)
    project = ws / 'sakura-hdm'
    logging.disable(logging.CRITICAL)
    from modelscope_hub import HubApi

    try:
        ws.mkdir(parents=True, exist_ok=True)
        if not project.exists():
            subprocess.run(['git', 'clone', 'https://github.com/leafmoone/sakura-hdm.git', str(project)], check=True,
                           env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'},
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if project.is_symlink() or not (project / 'configs/train_256_mage_xut.yaml').is_file():
            raise RestoreError('Clone the Sakura-HDM repository at <workspace-root>/sakura-hdm')
        if (project / 'tmp/data-mix/state-24-workers/data.sock').exists():
            raise RestoreError('Refusing to restore over a running SDS host')
        api: Hub = HubApi(token=token)
        with tempfile.TemporaryDirectory(prefix='.redeploy-', dir=project) as stage:
            checkpoint = restore(api, opt, project, Path(stage))
        print('Restore complete. Inject the SDS read token and publisher write token separately, then run:')
        if opt.skip_env:
            print('Provision a compatible .venv first; --skip-env did not install it.')
        print('\n'.join(commands(opt, project, checkpoint)))
        return 0
    except RestoreError as error:
        print(f'Restore failed: {error}', file=sys.stderr)
    except Exception as error:
        print(f'Restore failed ({type(error).__name__}); SDK error details suppressed', file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
