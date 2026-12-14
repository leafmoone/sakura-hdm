from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
import io
import json
import math
from pathlib import Path
import random
import struct
import tarfile
from typing import TYPE_CHECKING, Protocol, TypeVar, cast
import zlib

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .config import CaptionDropout, DataConfig, TrainConfig

if TYPE_CHECKING:
    from sakuramoon.data.buckets import BucketAssignment, BucketShape, StageEdge
    from sakuramoon.data.caption import CaptionFields, CaptionPlan


class Tokenizer(Protocol):
    pad_token_id: int | None
    eos_token_id: int | None
    bos_token_id: int | None

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


@dataclass(frozen=True)
class PreparedMicroBatch:
    pixels_uint8: torch.Tensor
    pos_map: torch.Tensor
    aspect_ratio: torch.Tensor
    input_ids: torch.Tensor
    lengths: tuple[int, ...]
    prompts: list[str]

    def pin_memory(self) -> PreparedMicroBatch:
        return self._map(torch.Tensor.pin_memory)

    def _map(self, fn: TensorMap) -> PreparedMicroBatch:
        return PreparedMicroBatch(fn(self.pixels_uint8), fn(self.pos_map), fn(self.aspect_ratio),
                                  fn(self.input_ids), self.lengths, self.prompts)

    def on_device(self, device: torch.device) -> PreparedMicroBatch:
        return self._map(lambda t: t.to(device, non_blocking=True))

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        for tensor in (self.pixels_uint8, self.pos_map, self.aspect_ratio, self.input_ids):
            tensor.record_stream(stream)


class TensorMap(Protocol):
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class PreparedRow:
    pixels: torch.Tensor
    pos: torch.Tensor
    aspect: float
    prompt: str
    input_ids: tuple[int, ...]


def load_tokenizer(model_dir: Path) -> Tokenizer:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


def padding_id(tokenizer: Tokenizer) -> int:
    for token in (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id):
        if token is not None:
            return token
    raise ValueError('Qwen tokenizer has no PAD, EOS, or BOS token')


def tokenize_prompt(prompt: str, tokenizer: Tokenizer, limit: int) -> tuple[int, ...]:
    return tuple(tokenizer.encode(prompt, add_special_tokens=False)[:limit] or [padding_id(tokenizer)])


def pack_sequences(tokens: list[tuple[int, ...]]) -> tuple[torch.Tensor, tuple[int, ...]]:
    return torch.tensor([token for row in tokens for token in row], dtype=torch.long), tuple(map(len, tokens))


def pad_sequences(tokens: list[tuple[int, ...]], pad: int) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    lengths = tuple(map(len, tokens))
    width = max(lengths)
    ids = torch.tensor([row + (pad,) * (width - len(row)) for row in tokens], dtype=torch.long)
    mask = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    return ids, mask, lengths


def apply_name_binding(plan: CaptionPlan, fields: CaptionFields, dropout: CaptionDropout, seed: int) -> CaptionPlan:
    """Optionally route a no-NL sample into a character- or artist-binding prompt without hardcoded tag lists."""
    if not (dropout.character_bind > 0 or dropout.artist_bind > 0):
        return plan
    if plan.all_condition_dropped or not plan.dropout_hits.nl_all:
        return plan
    from sakuramoon.data.caption import CaptionTag, Tag, _seed, tag_match_key  # type: ignore[import-not-found]

    def unique_tags(items: tuple[Tag, ...]) -> tuple[Tag, ...]:
        seen: set[str] = set()
        kept: list[Tag] = []
        for tag in items:
            key = tag_match_key(tag.text)
            if key not in seen:
                seen.add(key)
                kept.append(tag)
        return tuple(kept)

    rng = random.Random(_seed(seed, 'name_bind:v1'))
    chars = unique_tags(fields.character)
    artists = unique_tags(fields.artists)
    lo, hi = dropout.bind_short_tags

    if dropout.character_bind > 0 and len(chars) == 1 and rng.random() < dropout.character_bind:
        chosen_tags = [CaptionTag(source='character', tag=chars[0])]
        if rng.random() >= dropout.bind_pure_ratio and fields.candidate_tags and hi > 0:
            candidate_keys = frozenset(tag_match_key(item) for item in fields.candidate_tags)
            pool = [tag for tag in unique_tags(fields.general) if tag_match_key(tag.canonical) not in candidate_keys]
            if pool:
                count = min(len(pool), rng.randint(lo, hi))
                chosen_tags.extend(CaptionTag(source='general', tag=tag) for tag in rng.sample(pool, count))
        return replace(plan, tags=tuple(chosen_tags), condition=None, nl_text=None, selected_nl=None)

    if dropout.artist_bind > 0 and len(artists) == 1 and rng.random() < dropout.artist_bind:
        chosen_tags = [CaptionTag(source='artist', tag=artists[0])]
        if rng.random() >= dropout.bind_pure_ratio and hi > 0:
            pool = list(unique_tags(fields.general))
            if pool:
                count = min(len(pool), rng.randint(lo, hi))
                chosen_tags.extend(CaptionTag(source='general', tag=tag) for tag in rng.sample(pool, count))
        return replace(plan, tags=tuple(chosen_tags), condition=None, nl_text=None, selected_nl=None)

    return plan


def render_prompt(plan: CaptionPlan, tokenizer: Tokenizer, limit: int) -> tuple[str, tuple[int, ...]]:
    from sakuramoon.data.serialize import render_caption_segments

    priority = {'artist': 0, 'character': 1}
    plan = replace(plan, tags=tuple(sorted(plan.tags, key=lambda item: priority.get(item.source, 2))))
    while True:
        body, _ = render_caption_segments(plan)
        ids = tokenizer.encode(body, add_special_tokens=False)
        if len(ids) <= limit:
            return body, tuple(ids or [padding_id(tokenizer)])
        if plan.nl_text is not None:
            plan = replace(plan, nl_text=None, selected_nl=None)
        elif plan.tags:
            plan = replace(plan, tags=plan.tags[:-1])
        else:
            return '', (padding_id(tokenizer),)


def make_cropped_pos(top: float, left: float, full_height: float, full_width: float,
                     out_height: int, out_width: int) -> torch.Tensor:
    scale = max(full_height, full_width)
    y = ((torch.arange(out_height, dtype=torch.float32) + top + 0.5) * 2 - full_height) / scale
    x = ((torch.arange(out_width, dtype=torch.float32) + left + 0.5) * 2 - full_width) / scale
    return torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=-1).reshape(-1, 2)


def image_aspect(mode: str, target_h: int, target_w: int, legacy_ratio: float) -> float:
    if mode == 'log_target':
        return math.log(target_w / target_h)
    if mode == 'log_source':
        return math.log(legacy_ratio)
    return legacy_ratio


def shifted_crop(image: Image.Image, source_size: tuple[int, int], target_size: tuple[int, int],
                 alignment: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    w, h = source_size
    target_h, target_w = target_size
    scale = max(target_w / w, target_h / h)
    rw, rh = max(target_w, int(w * scale)), max(target_h, int(h * scale))
    rng = random.Random(seed)
    left = rng.randrange(rw - target_w) if rw > target_w else 0
    top = rng.randrange(rh - target_h) if rh > target_h else 0
    # Draft JPEGs have fewer decoded pixels but keep the original crop coordinates and aspect.
    dw, dh = image.size
    box = (left * dw / rw, top * dh / rh, (left + target_w) * dw / rw, (top + target_h) * dh / rh)
    cropped = image.resize((target_w, target_h), Image.Resampling.BICUBIC, box=box)
    pixels = torch.from_numpy(np.array(cropped, dtype=np.uint8)).permute(2, 0, 1)
    pos = make_cropped_pos(top / alignment, left / alignment, rh / alignment, rw / alignment,
                           target_h // alignment, target_w // alignment)
    return pixels, pos, w / h


def arb_buckets(config: DataConfig) -> tuple[BucketShape, ...]:
    if not config.arb.enabled:
        return ()
    from sakuramoon.config.schema import DataBucketsConfig
    from sakuramoon.data.buckets import generate_base_buckets, scale_buckets

    arb = config.arb
    base = generate_base_buckets(DataBucketsConfig(base_area_px=arb.base_area, quantum_px=arb.quantum,
        min_short_edge_px=arb.min_short_edge, max_aspect_ratio=arb.max_aspect_ratio, transpose_closed=True))
    shapes = tuple(s for s in scale_buckets(base, cast('StageEdge', config.resolution[0]))
                   if s.height % config.crop_alignment == s.width % config.crop_alignment == 0)
    if not shapes:
        raise ValueError(f'No ARB buckets aligned to {config.crop_alignment} at {config.resolution}')
    return shapes


def bucketed_crop(image: Image.Image, assignment: BucketAssignment, alignment: int,
                  seed: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    bw, bh = assignment.bucket.width, assignment.bucket.height
    rw, rh = assignment.resized_width, assignment.resized_height
    rng = random.Random(seed)
    left, top = rng.randrange(rw - bw + 1), rng.randrange(rh - bh + 1)
    dw, dh = image.size
    box = left * dw / rw, top * dh / rh, (left + bw) * dw / rw, (top + bh) * dh / rh
    crop = image.resize((bw, bh), Image.Resampling.BICUBIC, box=box)
    pixels = torch.from_numpy(np.array(crop, dtype=np.uint8)).permute(2, 0, 1)
    th, tw = bh // alignment, bw // alignment
    pos = make_cropped_pos(top / alignment, left / alignment, rh / alignment, rw / alignment, th, tw)
    return pixels, pos, assignment.source_width / assignment.source_height


def collate_rows(rows: list[PreparedRow]) -> PreparedMicroBatch:
    ids, lengths = pack_sequences([row.input_ids for row in rows])
    return PreparedMicroBatch(torch.stack([row.pixels for row in rows]).contiguous(),
                              torch.stack([row.pos for row in rows]),
                              torch.tensor([row.aspect for row in rows], dtype=torch.float32),
                              ids, lengths, [row.prompt for row in rows])


def read_rows(path: Path, shard_name: str, cycle: int, config: TrainConfig, tokenizer: Tokenizer) -> Iterator[PreparedRow]:
    import webdataset
    from sakuramoon.config.schema import DataTransparentBackgroundConfig
    from sakuramoon.data import caption
    from sakuramoon.data.buckets import BucketRejection, assign_bucket
    from sakuramoon.data.image_ops import ImageMetadataError, ImageRejected, normalize_image
    from sakuramoon.data.metadata import MetadataFieldMapping, parse_shard_metadata
    from sakuramoon.data.pipeline import (PipelineSampleError, PipelineSampleRejected, _MAX_DECODE_DIMENSION,
                                          _MAX_DECODE_PIXELS, _image_bytes, _probe_image_dimensions, rng_identity)
    from sakuramoon.data.production import adapt_modelscope_metadata, parse_modelscope_caption_fields
    from sakuramoon.data.transparent_white import apply_transparent_white

    dropout = config.caption.dropout
    # This pinned SakuraMoon API exposes this probability as a module constant, not a plan argument.
    caption.ALL_CONDITION_DROPOUT = dropout.all_condition
    probabilities = caption.CaptionDropoutProbabilities(condition_route=1.0, condition_only=0.0,
                                                        tag=dropout.tag, candidate_source=dropout.candidate_source,
                                                        nl=caption.NlDropoutProbabilities(**asdict(dropout.nl)), nl_all=dropout.nl_all)
    alpha = DataTransparentBackgroundConfig(**asdict(config.data.transparent_background))
    field_map = MetadataFieldMapping(id_field='id')
    target_h, target_w = config.data.resolution
    buckets = arb_buckets(config.data)
    min_long = min((s.width for s in buckets), default=0)
    min_short = min((min(s.width, s.height) for s in buckets), default=min(target_h, target_w))
    stage = f'train-{target_h}x{target_w}'
    padding_id(tokenizer)

    def handle_archive_error(error: Exception) -> bool:
        if isinstance(error, (tarfile.TarError, EOFError, OSError)):
            return webdataset.warn_and_continue(error)
        raise error

    rows = webdataset.WebDataset([str(path)], shardshuffle=False, nodesplitter=None, workersplitter=None,
                                 handler=handle_archive_error, empty_check=False)
    for raw in rows:
        if 'json' not in raw:
            continue
        try:
            metadata = json.loads(raw['json'])
            if not isinstance(metadata, dict):
                continue
            sample = parse_shard_metadata(adapt_modelscope_metadata(metadata), fields=field_map,
                                          sample_key=f'{shard_name}\0{raw["__key__"]}')
            rng = rng_identity(base_seed=config.runtime.seed, stage=stage, cycle_index=cycle, sample_id=sample.id)
            fields = parse_modelscope_caption_fields(metadata)
            payload = _image_bytes(raw)
            width, height = _probe_image_dimensions(payload)
            if (width * height > _MAX_DECODE_PIXELS or max(width, height) > _MAX_DECODE_DIMENSION
                    or (config.data.no_upscale and (max(width, height) < min_long or min(width, height) < min_short))):
                continue
            with Image.open(io.BytesIO(payload)) as decoded:
                crop_w, crop_h = target_w, target_h
                if buckets and 'exif' not in decoded.info:
                    candidate = assign_bucket(width, height, buckets, min_crop_retention=config.data.arb.min_crop_retention)
                    if not isinstance(candidate, BucketRejection):
                        crop_w, crop_h = candidate.bucket.width, candidate.bucket.height
                scale = max(crop_w / width, crop_h / height)
                drafted = (decoded.format == 'JPEG' and decoded.mode in ('RGB', 'YCbCr')
                           and 'exif' not in decoded.info and scale < 0.5)
                if drafted:
                    decoded.draft('RGB', (2 * max(crop_w, int(width * scale)), 2 * max(crop_h, int(height * scale))))
                if alpha.enabled:
                    result = apply_transparent_white(decoded, fields, alpha)
                    if result.outcome.is_reject:
                        continue
                    decoded, fields = result.image, result.fields
                image = normalize_image(decoded)
                source_size = (width, height) if drafted else image.size
                if buckets:
                    assignment = assign_bucket(*source_size, buckets, min_crop_retention=config.data.arb.min_crop_retention)
                    if isinstance(assignment, BucketRejection):
                        continue
                    pixels, pos, aspect = bucketed_crop(image, assignment, config.data.crop_alignment, rng.crop_seed)
                else:
                    if config.data.no_upscale and (source_size[0] < target_w or source_size[1] < target_h):
                        continue
                    pixels, pos, aspect = shifted_crop(image, source_size, config.data.resolution, config.data.crop_alignment, rng.crop_seed)
            plan = caption.build_caption_plan(fields, probabilities, condition_mode='artist', seed=rng.caption_seed)
            plan = apply_name_binding(plan, fields, dropout, rng.caption_seed)
            suffix_reserve = 5 if config.model.qwen.prompt_framing == 'qwen_image' else 0
            prompt, ids = render_prompt(plan, tokenizer, max(1, config.model.qwen.max_tokens - suffix_reserve))
        except (PipelineSampleRejected, PipelineSampleError, ImageMetadataError, ImageRejected,
                OSError, SyntaxError, ValueError, TypeError, MemoryError, UnicodeDecodeError,
                Image.DecompressionBombError, json.JSONDecodeError, struct.error, zlib.error):
            # A malformed member must not stop the worker or discard its valid siblings.
            continue
        height, width = pixels.shape[-2:]
        aspect = image_aspect(config.data.aspect_mode, height, width, aspect)
        yield PreparedRow(pixels, pos, aspect, prompt, ids)


T = TypeVar('T')


def buffered_shuffle(rows: Iterable[T], capacity: int, rng: random.Random) -> Iterator[T]:
    buffer: list[T] = []
    for row in rows:
        if len(buffer) < capacity:
            buffer.append(row)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = row
    rng.shuffle(buffer)
    yield from buffer


class MicroBatchStream(IterableDataset[PreparedMicroBatch]):
    def __init__(self, config: TrainConfig, root: Path, rank: int, world_size: int, replay: tuple[Path, ...]) -> None:
        super().__init__()
        self.config, self.root = config, root
        self.rank, self.world_size, self.replay = rank, world_size, replay

    def _rows(self, tokenizer: Tokenizer, worker: int, workers: int) -> Iterator[PreparedRow]:
        if self.replay:
            paths = self.replay[self.rank * workers + worker::self.world_size * workers]
            if not paths:
                raise ValueError('Provide at least one cached TAR per rank/loader worker')
            cycle = 0
            while True:
                seen = False
                for path in paths:
                    for row in read_rows(path, str(path), cycle, self.config, tokenizer):
                        seen = True
                        yield row
                if not seen:
                    raise RuntimeError('Cached replay produced no decodable samples; check TARs and resolution')
                cycle += 1
        else:
            from sakuradatasetservice import DataServiceClient, RankedDataServiceClient

            delegate = DataServiceClient((self.root / self.config.paths.sds_socket).resolve(),
                                         worker_count=workers * self.world_size,
                                         request_timeout_seconds=self.config.data.request_timeout_seconds)
            client = RankedDataServiceClient(delegate, rank=self.rank, workers_per_rank=workers, world_size=self.world_size)
            for lease in client.iter_leases(worker):
                with lease as shard:
                    rows = list(read_rows(shard.local_path, shard.record.path, shard.cycle_index, self.config, tokenizer))
                # Release the TAR before worker prefetch/batching can pause emission.
                yield from rows

    def __iter__(self) -> Iterator[PreparedMicroBatch]:
        worker = get_worker_info()
        index, count = (worker.id, worker.num_workers) if worker is not None else (0, 1)
        rng = random.Random(self.config.runtime.seed + self.rank * count + index)
        tokenizer = load_tokenizer(self.root / self.config.paths.qwen_dir)
        size = self.config.optim.micro_batch_size
        window_limit = size * self.config.data.length_sort_window_batches
        fixed: list[PreparedRow] = []
        windows: dict[tuple[int, int], list[PreparedRow]] = defaultdict(list)
        arb = self.config.data.arb.enabled
        for row in buffered_shuffle(self._rows(tokenizer, index, count), self.config.data.shuffle_buffer, rng):
            window = windows[row.pixels.shape[1], row.pixels.shape[2]] if arb else fixed
            window.append(row)
            if len(window) == window_limit:
                window.sort(key=lambda item: len(item.input_ids))
                batches = [window[i:i + size] for i in range(0, len(window), size)]
                rng.shuffle(batches)
                for batch in batches:
                    yield collate_rows(batch)
                window.clear()
        for window in windows.values() if arb else (fixed,):
            window.sort(key=lambda item: len(item.input_ids))
            for i in range(0, len(window) - size + 1, size):
                yield collate_rows(window[i:i + size])


def make_loader(config: TrainConfig, root: Path, rank: int, world_size: int, replay: tuple[Path, ...]) -> DataLoader[PreparedMicroBatch]:
    workers = config.data.num_workers
    return DataLoader(MicroBatchStream(config, root, rank, world_size, replay), batch_size=None,
                      num_workers=workers, persistent_workers=workers > 0, pin_memory=config.data.pin_memory,
                      prefetch_factor=config.data.prefetch_factor if workers else None,
                      multiprocessing_context='spawn' if workers else None)


class CudaPrefetcher:
    def __init__(self, batches: Iterable[PreparedMicroBatch], device: torch.device) -> None:
        self.batches = iter(batches)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.pending: PreparedMicroBatch | None = None
        self._load()

    def _load(self) -> None:
        cpu = next(self.batches, None)
        with torch.cuda.stream(self.stream):
            self.pending = None if cpu is None else cpu.on_device(self.device)

    def __iter__(self) -> CudaPrefetcher:
        return self

    def __next__(self) -> PreparedMicroBatch:
        batch = self.pending
        if batch is None:
            raise StopIteration
        compute = torch.cuda.current_stream(self.device)
        compute.wait_stream(self.stream)
        batch.record_stream(compute)
        self._load()
        return batch
