from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
import io
import json
from pathlib import Path
import random
import struct
import tarfile
from typing import TYPE_CHECKING, Protocol, TypeVar
import zlib

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .config import DataConfig, TrainConfig

if TYPE_CHECKING:
    from sakuramoon.data.caption import CaptionPlan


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


def render_prompt(plan: CaptionPlan, tokenizer: Tokenizer, limit: int) -> tuple[str, tuple[int, ...]]:
    from sakuramoon.data.serialize import render_caption_segments

    while True:
        body, condition = render_caption_segments(plan)
        text = '\n\n'.join(segment for segment in (body, condition) if segment)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= limit:
            return text, tuple(ids or [padding_id(tokenizer)])
        if plan.nl_text is not None:
            plan = replace(plan, nl_text=None, selected_nl=None)
        elif plan.tags:
            plan = replace(plan, tags=plan.tags[:-1])
        elif plan.condition is not None and len(plan.condition.tags) > 1:
            plan = replace(plan, condition=replace(plan.condition, tags=plan.condition.tags[:-1]))
        else:
            return text, tuple(ids[:limit])


def make_cropped_pos(top: int, left: int, height: int, width: int, edge: int) -> torch.Tensor:
    scale = max(height, width)
    y = ((torch.arange(top, top + edge, dtype=torch.float32) + 0.5) * 2 - height) / scale
    x = ((torch.arange(left, left + edge, dtype=torch.float32) + 0.5) * 2 - width) / scale
    return torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=-1).reshape(-1, 2)


def shifted_square_crop(image: Image.Image, source_size: tuple[int, int], edge: int,
                        alignment: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    w, h = source_size
    scale = edge / min(w, h)
    rw, rh = max(edge, int(w * scale)), max(edge, int(h * scale))
    rng = random.Random(seed)
    left = rng.randrange(rw - edge) if rw > edge else 0
    top = rng.randrange(rh - edge) if rh > edge else 0
    # Draft JPEGs have fewer decoded pixels but keep the original crop coordinates and aspect.
    dw, dh = image.size
    box = (left * dw / rw, top * dh / rh, (left + edge) * dw / rw, (top + edge) * dh / rh)
    cropped = image.resize((edge, edge), Image.Resampling.BICUBIC, box=box)
    pixels = torch.from_numpy(np.array(cropped, dtype=np.uint8)).permute(2, 0, 1)
    pos = make_cropped_pos(top // alignment, left // alignment, rh // alignment, rw // alignment, edge // alignment)
    return pixels, pos, w / h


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
    from sakuramoon.data.image_ops import ImageMetadataError, ImageRejected, normalize_image
    from sakuramoon.data.metadata import MetadataFieldMapping, parse_shard_metadata
    from sakuramoon.data.pipeline import (PipelineSampleError, PipelineSampleRejected, _MAX_DECODE_DIMENSION,
                                          _MAX_DECODE_PIXELS, _image_bytes, _probe_image_dimensions, rng_identity)
    from sakuramoon.data.production import adapt_modelscope_metadata, parse_modelscope_caption_fields
    from sakuramoon.data.transparent_white import apply_transparent_white

    dropout = config.caption.dropout
    # This pinned SakuraMoon API exposes this probability as a module constant, not a plan argument.
    caption.ALL_CONDITION_DROPOUT = dropout.all_condition
    probabilities = caption.CaptionDropoutProbabilities(dropout.condition_route, dropout.condition_only,
                                                        dropout.tag, dropout.candidate_source,
                                                        caption.NlDropoutProbabilities(**asdict(dropout.nl)))
    alpha = DataTransparentBackgroundConfig(**asdict(config.data.transparent_background))
    field_map = MetadataFieldMapping(id_field='id')
    edge = config.data.resolution[0]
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
            rng = rng_identity(base_seed=config.runtime.seed, stage='train256', cycle_index=cycle, sample_id=sample.id)
            fields = parse_modelscope_caption_fields(metadata)
            payload = _image_bytes(raw)
            width, height = _probe_image_dimensions(payload)
            if (width * height > _MAX_DECODE_PIXELS or max(width, height) > _MAX_DECODE_DIMENSION
                    or (config.data.no_upscale and min(width, height) < edge)):
                continue
            with Image.open(io.BytesIO(payload)) as decoded:
                drafted = (decoded.format == 'JPEG' and decoded.mode in ('RGB', 'YCbCr')
                           and 'exif' not in decoded.info and max(width, height) > 1024)
                if drafted:
                    scale = edge / min(width, height)
                    decoded.draft('RGB', (2 * max(edge, int(width * scale)), 2 * max(edge, int(height * scale))))
                if alpha.enabled:
                    result = apply_transparent_white(decoded, fields, alpha)
                    if result.outcome.is_reject:
                        continue
                    decoded, fields = result.image, result.fields
                image = normalize_image(decoded)
                source_size = (width, height) if drafted else image.size
                pixels, pos, aspect = shifted_square_crop(image, source_size, edge, config.data.crop_alignment, rng.crop_seed)
            plan = caption.build_caption_plan(fields, probabilities, condition_mode='artist_or_character', seed=rng.caption_seed)
            prompt, ids = render_prompt(plan, tokenizer, config.model.qwen.max_tokens)
        except (PipelineSampleRejected, PipelineSampleError, ImageMetadataError, ImageRejected,
                OSError, SyntaxError, ValueError, TypeError, MemoryError, UnicodeDecodeError,
                Image.DecompressionBombError, json.JSONDecodeError, struct.error, zlib.error):
            # A malformed member must not stop the worker or discard its valid siblings.
            continue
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
        window: list[PreparedRow] = []
        for row in buffered_shuffle(self._rows(tokenizer, index, count), self.config.data.shuffle_buffer, rng):
            window.append(row)
            if len(window) == window_limit:
                window.sort(key=lambda item: len(item.input_ids))
                batches = [window[i:i + size] for i in range(0, len(window), size)]
                rng.shuffle(batches)
                for batch in batches:
                    yield collate_rows(batch)
                window.clear()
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
