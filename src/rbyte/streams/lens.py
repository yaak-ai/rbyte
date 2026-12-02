"""Camera frames through the lens transform (yaak-ai/lens).

lens is the one camera preprocessing transform for training and serving: a plain
``lens/v1`` spec (YAML / JSON config node, no ``_target_``) whose *contract*
(``contract_sha256``) names exactly the tensor the model sees. Two sources here
produce that tensor for training:

- :class:`LensFrameCacheSource` reads a lens frame cache,
  ``<camera>/frames/<contract_sha256[:16]>/`` (pre-normalisation RGB8 PNGs plus
  ``SPEC.json``), and refuses a cache whose contract differs from the configured
  one. CPU only.
- :class:`LensNvdecVideoSource` decodes clips straight from the video with NVDEC
  (PyNvVideoCodec, NV12 in device memory) and runs the lens CUDA plan on them.
  Bit-identical to the cache made from the same video (H.264 / HEVC decoding is
  bit-exact), so the two are interchangeable.

:class:`rbyte.streams.video.TorchCodecVideoSource` is unchanged and is not a lens
source: its RGB comes from torchcodec's own colour conversion at full resolution,
followed by whatever resize the config adds (see docs/lens.md).

``lens`` and ``PyNvVideoCodec`` are imported lazily, only by the code that needs them.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum, unique
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, final, override

import numpy as np
import numpy.typing as npt
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import ConfigDict, validate_call
from torch import Tensor

from rbyte.streams.base import StreamSource

if TYPE_CHECKING:
    from types import ModuleType

SPEC_JSON = "SPEC.json"
_SHA256_HEX_LEN = 64

type Spec = object  # a lens/v1 spec: config node, dict, JSON / YAML, or template name
type Record = dict[str, object]


class LensContractError(RuntimeError):
    """A source was made with (or would produce) a different lens contract."""


@unique
class LensOutput(StrEnum):
    #: pre-normalisation RGB8 image, uint8 [..., H, W, 3] (what a frame cache stores)
    RGB8 = "rgb8"
    #: the spec's output tensor (dtype, layout, normalisation), identical to serving
    NORMALIZED = "normalized"


def _lens() -> ModuleType:
    try:
        import lens  # ruff: ignore[import-outside-top-level]
    except ImportError as e:
        msg = (
            "this needs the lens package: uv pip install "
            "'yaak-lens @ git+https://github.com/yaak-ai/lens@b7f80a62f3f81fd142c0e1470811f1b03b08c6ac'"
        )
        raise ImportError(msg) from e
    return lens


# OmegaConf node -> plain containers, so specs hash the same however they arrive
def _plain(node: object) -> object:
    if isinstance(node, DictConfig | ListConfig):
        return OmegaConf.to_container(node, resolve=True)
    return node


def _as_list(x: object) -> list[object]:
    x = _plain(x)
    if x is None:
        return []
    if isinstance(x, str | Mapping):
        return [x]
    if isinstance(x, Sequence):
        return list(x)
    return [x]


# A validated lens spec from a config node, a dict, a JSON / YAML path or string,
# or a frozen legacy template name ("d12_v1").
def load_spec(spec: Spec) -> dict[str, object]:
    lens = _lens()
    spec = _plain(spec)
    if isinstance(spec, str) and spec in lens.LEGACY_TEMPLATES:
        return lens.legacy_spec(spec)
    return lens.load(spec)


# The accepted contract digests: those of `spec` (one spec or a list) plus any
# `contract_sha256` (one hex digest or a list, e.g. read from a checkpoint). A list
# covers datasets whose videos differ in size: D12's d12_v1 (1080p) and d12_v1_720p
# have different contracts, because the input size is part of the contract.
def expected_contracts(
    spec: Spec | None = None, contract_sha256: str | Sequence[str] | None = None
) -> set[str]:
    out = {str(c).lower() for c in _as_list(contract_sha256)}
    specs = _as_list(spec)
    if specs:
        lens = _lens()
        out |= {lens.contract_sha256(load_spec(s)) for s in specs}
    for c in out:
        if len(c) != _SHA256_HEX_LEN or any(ch not in "0123456789abcdef" for ch in c):
            msg = f"not a sha256 hex digest: {c!r}"
            raise ValueError(msg)
    if not out:
        msg = "configure `spec` and/or `contract_sha256`: lens never runs unchecked"
        raise ValueError(msg)
    return out


# PNG bytes -> uint8 [H, W, 3] RGB (Pillow); lossless, so these are the cached bytes
def decode_png_rgb(data: bytes) -> npt.NDArray[np.uint8]:
    from PIL import Image  # ruff: ignore[import-outside-top-level]

    with Image.open(BytesIO(data)) as im:
        if im.mode != "RGB":
            msg = f"lens frame cache PNG must be 8-bit RGB, got mode {im.mode}"
            raise ValueError(msg)
        return np.array(im)  # writable copy (torch.from_numpy wants one)


def _short(contracts: set[str]) -> str:
    return ", ".join(sorted(c[:16] for c in contracts))


# Assert that the frame cache in `path` was made with one of the `expected` contracts
# and return its SPEC.json record (or a synthetic one for a known pre-lens cache).
# - With SPEC.json: its contract_sha256 must be expected; with lens installed, its
#   contract must also hash to that digest.
# - Without SPEC.json: only caches in lens.cache.KNOWN_CACHES (made before lens and
#   proven byte-identical to lens templates, e.g. D12 `256x144_kit`), and only if one
#   of their templates' contracts is expected. Such a cache spans several templates
#   (1080p and 720p jobs), so this check cannot tell them apart per job.
def check_cache(
    path: str | os.PathLike[str], expected: set[str], *, allow_known_caches: bool = True
) -> Record:
    d = Path(path)
    if not d.is_dir():
        msg = f"{d}: frame cache directory not found"
        raise FileNotFoundError(msg)
    spec_json = d / SPEC_JSON
    if spec_json.is_file():
        rec = json.loads(spec_json.read_text())
        got = str(rec.get("contract_sha256", "")).lower()
        try:
            lens = _lens()
        except ImportError:
            lens = None
        if lens is not None and "contract" in rec:
            digest = hashlib.sha256(lens.canonical(rec["contract"])).hexdigest()
            if digest != got:
                msg = f"{spec_json}: contract does not hash to its contract_sha256"
                raise LensContractError(msg)
        if got not in expected:
            msg = (
                f"{d}: cache contract {got[:16]} is not the configured one "
                f"({_short(expected)})"
            )
            raise LensContractError(msg)
        return rec

    if allow_known_caches:
        lens = _lens()
        import lens.cache  # ruff: ignore[import-outside-top-level]

        known = lens.cache.KNOWN_CACHES.get(d.name)
        if known is not None:
            contracts = {
                lens.contract_sha256(lens.legacy_spec(t)): t for t in known["templates"]
            }
            hit = expected & contracts.keys()
            if not hit:
                msg = (
                    f"{d}: known cache {d.name!r} holds {sorted(contracts.values())}, "
                    "none of which has a configured contract"
                )
                raise LensContractError(msg)
            c = min(hit)
            return {
                "contract_sha256": c,
                "spec": lens.legacy_spec(contracts[c]),
                "known_cache": d.name,
                "templates": sorted(contracts.values()),
            }
    msg = f"{d}: no {SPEC_JSON} and not a known lens cache; cannot check its contract"
    raise LensContractError(msg)


# A two-level cache (lens.cache.write_prefix_record): SPEC.json with stage prefix_rgb8.
def _is_prefix_cache(d: Path) -> bool:
    spec_json = d / SPEC_JSON
    if not spec_json.is_file():
        return False
    return json.loads(spec_json.read_text()).get("stage") == "prefix_rgb8"


def _unique(indexes: Sequence[int]) -> tuple[list[int], list[int]]:
    uniq = sorted(set(indexes))
    pos = {v: i for i, v in enumerate(uniq)}
    return uniq, [pos[i] for i in indexes]


@final
class LensFrameCacheSource(StreamSource[int]):
    """Frames from a lens frame cache, checked against the configured contract.

    ``path``: the cache directory, ``<camera>/frames/<contract_sha256[:16]>``, or a
    known pre-lens cache such as D12 ``frames/256x144_kit``.
    ``spec`` / ``contract_sha256``: the accepted contract(s); see
    :func:`expected_contracts`. The check runs on construction.
    ``output``: ``rgb8`` (uint8 [H, W, 3], as cached) or ``normalized`` (the spec's
    tensor via ``lens.Normalize``, bit-identical to what serving feeds the model).
    """

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def __init__(  # ruff: ignore[too-many-arguments]
        self,
        *,
        path: str | os.PathLike[str],
        spec: Spec | None = None,
        contract_sha256: str | Sequence[str] | None = None,
        output: LensOutput = LensOutput.RGB8,
        decoder: Callable[[bytes], npt.ArrayLike] | None = None,
        frame_name: str = "{:06d}.png",
        index_transform: Callable[..., int] | None = None,
        allow_known_caches: bool = True,
    ) -> None:
        self._dir = Path(path)
        self._decoder = decoder or decode_png_rgb
        self._frame_name = frame_name
        self._index_transform = index_transform
        self._normalize: Callable[[npt.NDArray[np.uint8]], npt.ArrayLike] | None = None
        self._split: Any = None
        if _is_prefix_cache(self._dir):
            # a two-level cache: the frames are a prefix of the model's spec (input +
            # its first ops, RGB8); the tail (the other ops + normalisation) runs on
            # load
            self._init_prefix(spec, output)
        else:
            self._expected = expected_contracts(spec, contract_sha256)
            self._record = check_cache(
                self._dir, self._expected, allow_known_caches=allow_known_caches
            )
            if output is LensOutput.NORMALIZED:
                specs = _as_list(spec)
                norm_spec = load_spec(
                    specs[0] if len(specs) == 1 else self._record["spec"]
                )
                self._normalize = _lens().Normalize(norm_spec)
        frames = self._record.get("frames")
        self._frames = int(frames) if isinstance(frames, int) else None

    def _init_prefix(self, spec: Spec | None, output: LensOutput) -> None:
        specs = _as_list(spec)
        if len(specs) != 1:
            msg = (
                f"{self._dir}: a prefix cache needs the model's one full `spec` (the "
                "cache "
                "holds its first ops; the rest runs on load)"
            )
            raise ValueError(msg)
        _lens()
        import lens  # ruff: ignore[import-outside-top-level]
        import lens.cache  # ruff: ignore[import-outside-top-level]

        model = load_spec(specs[0])
        try:
            self._split = lens.cache.assert_prefix_cache(self._dir, model)
        except lens.cache.CacheMismatch as e:
            raise LensContractError(str(e)) from None
        self._record = lens.cache.read_spec_json(self._dir)
        self._expected = {lens.contract_sha256(model)}
        if output is LensOutput.NORMALIZED:
            plan = self._split.tail_plan()
            self._normalize = plan.run_cpu

    @property
    def contract_sha256(self) -> str:
        """The cache's contract (for a prefix cache: the prefix's)."""
        return str(self._record["contract_sha256"])

    @property
    def split(self) -> Any:  # ruff: ignore[any-type]
        """The lens Split of a prefix cache (``prefix`` cached, ``tail`` on load)."""
        return self._split

    @property
    def record(self) -> Record:
        return self._record

    def _read(self, index: int) -> npt.NDArray[np.uint8]:
        if self._index_transform is not None:
            index = self._index_transform(index)
        if self._frames is not None and not 0 <= index < self._frames:
            msg = f"{self._dir}: frame {index} out of range ({self._frames} frames)"
            raise IndexError(msg)
        p = self._dir / self._frame_name.format(index)
        return np.asarray(self._decoder(p.read_bytes()), dtype=np.uint8)

    @override
    def __getitem__(self, indexes: int | Sequence[int]) -> Tensor:
        match indexes:
            case Sequence():
                rgb = np.stack([
                    self._read(int(i)) for i in cast("Sequence[int]", indexes)
                ])
            case _:
                rgb = self._read(int(cast("int", indexes)))
        if self._normalize is not None:
            # the tail plan takes [n, ...]
            if self._split is not None and rgb.ndim == 3:  # ruff: ignore[magic-value-comparison]
                return torch.from_numpy(
                    np.ascontiguousarray(self._normalize(rgb[None])[0])
                )
            return torch.from_numpy(np.ascontiguousarray(self._normalize(rgb)))
        return torch.from_numpy(rgb)


# Per-process state of LensNvdecVideoSource: prepared lens plans (shared by all
# sources with the same spec and GPU) and an LRU of open decoders.
@dataclass
class _Plan:
    transform: Callable[[Tensor], Tensor]
    nv12: Tensor  # NV12 staging buffer [max_frames, h * 3 / 2, w]


@dataclass
class _Process:
    pid: int
    plans: dict[tuple[str, int, str, int], _Plan] = field(default_factory=dict)
    decoders: OrderedDict[tuple[str, int], Any] = field(default_factory=OrderedDict)


_PROCESS: list[_Process] = []


def _process() -> _Process:
    if not _PROCESS or _PROCESS[0].pid != os.getpid():  # fresh after fork / spawn
        _PROCESS[:] = [_Process(pid=os.getpid())]
    return _PROCESS[0]


def _open_decoder(source: str, gpu: int, cap: int) -> Any:  # ruff: ignore[any-type]
    decoders = _process().decoders
    key = (source, gpu)
    dec = decoders.get(key)
    if dec is None:
        import PyNvVideoCodec as nvc  # ruff: ignore[camelcase-imported-as-lowercase, import-outside-top-level]

        while len(decoders) >= max(cap, 1):
            decoders.popitem(last=False)
        dec = nvc.SimpleDecoder(
            source,
            gpu_id=gpu,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE,  # ty: ignore
        )
        decoders[key] = dec
    else:
        decoders.move_to_end(key)
    return dec


@final
class LensNvdecVideoSource(StreamSource[int]):
    """Frames decoded with NVDEC and transformed by the lens CUDA plan of ``spec``.

    PyNvVideoCodec decodes to NV12 in device memory; lens runs the plan on it and the
    result stays on ``cuda:<gpu>``.

    ``spec``: the lens spec (contract). Its input instance is set to ``nv12`` /
    ``nvdec_nv12``, which leaves the contract unchanged; the video size must equal
    the spec's input size. ``contract_sha256`` (optional): digest(s) the contract
    must be in, e.g. the checkpoint's. ``output``: ``normalized`` (spec dtype and
    layout, default) or ``rgb8`` (uint8 [H, W, 3], what a frame cache stores).
    ``max_frames``: frames per lens launch and per NVDEC batch request.
    ``selftest``: run the lens golden self-test and the plan check (CPU == GPU, bit
    for bit) when the plan is first prepared in a process. ``max_open_decoders``:
    decoders kept open per process across all sources (least recently used closed).

    The decoder and the CUDA plan are created lazily per process on first access, so
    the source can be built in the main process of a DataLoader. CUDA does not
    survive ``fork``: use ``num_workers=0`` or the ``spawn`` / ``forkserver`` start
    method. NVDEC is the throughput ceiling (one decoder saturates it on an RTX 4090),
    so more workers per GPU do not help.
    """

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def __init__(  # ruff: ignore[too-many-arguments]
        self,
        *,
        source: str | os.PathLike[str],
        spec: Spec,
        gpu: int = 0,
        contract_sha256: str | Sequence[str] | None = None,
        output: LensOutput = LensOutput.NORMALIZED,
        max_frames: int = 16,
        selftest: bool = True,
        max_open_decoders: int = 32,
        index_transform: Callable[..., int] | None = None,
    ) -> None:
        lens = _lens()
        self._source = str(source)
        base = load_spec(spec)
        self._spec = lens.with_instance(base, format="nv12", source="nvdec_nv12")
        self._contract: str = lens.contract_sha256(self._spec)
        if self._contract != lens.contract_sha256(base):  # a lens invariant
            msg = "lens: the NV12 instance changed the contract"
            raise LensContractError(msg)
        if contract_sha256 is not None:
            want = expected_contracts(None, contract_sha256)
            if self._contract not in want:
                msg = (
                    f"spec contract {self._contract[:16]} is not the expected "
                    f"({_short(want)})"
                )
                raise LensContractError(msg)
        self._width, self._height = (int(v) for v in self._spec["input"]["size"])
        self._gpu = gpu
        self._output = output
        self._max_frames = max_frames
        self._selftest = selftest
        self._max_open_decoders = max_open_decoders
        self._index_transform = index_transform
        self._num_frames: int | None = None

    @property
    def contract_sha256(self) -> str:
        return self._contract

    @property
    def spec(self) -> dict[str, object]:
        return self._spec

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_num_frames"] = None
        return state

    def _plan(self) -> _Plan:
        lens = _lens()
        key = (
            lens.spec_sha256(self._spec),
            self._gpu,
            self._output.value,
            self._max_frames,
        )
        plans = _process().plans
        if key not in plans:
            # one prepared plan and NV12 staging buffer per spec and GPU per process:
            # the self-test runs once, not once per video
            transform = lens.Transform(
                self._spec,
                device=f"cuda:{self._gpu}",
                pre_norm=self._output is LensOutput.RGB8,
                max_ncam=self._max_frames,
                selftest=self._selftest,
            )
            nv12 = torch.empty(
                (self._max_frames, self._height * 3 // 2, self._width),
                dtype=torch.uint8,
                device=torch.device("cuda", self._gpu),
            )
            plans[key] = _Plan(transform=transform, nv12=nv12)
        return plans[key]

    def _decoder(self) -> Any:  # ruff: ignore[any-type]
        dec = _open_decoder(self._source, self._gpu, self._max_open_decoders)
        if self._num_frames is None:
            md = dec.get_stream_metadata()
            if (md.width, md.height) != (self._width, self._height):
                msg = (
                    f"{self._source}: video is {md.width}x{md.height}, "
                    f"spec input is {self._width}x{self._height}"
                )
                raise LensContractError(msg)
            self._num_frames = len(dec)
        return dec

    def __len__(self) -> int:
        with torch.cuda.device(self._gpu):
            self._decoder()
        assert self._num_frames is not None  # ruff: ignore[assert]
        return self._num_frames

    def _decode(self, uniq: list[int]) -> Tensor:
        with torch.cuda.device(self._gpu):
            plan = self._plan()
            dec = self._decoder()
            n_total = len(dec)
            for i in uniq:
                if not 0 <= i < n_total:
                    msg = f"{self._source}: frame {i} out of range ({n_total} frames)"
                    raise IndexError(msg)
            outs: list[Tensor] = []
            for k in range(0, len(uniq), self._max_frames):
                chunk = uniq[k : k + self._max_frames]
                frames = dec.get_batch_frames_by_index(chunk)
                if len(frames) != len(chunk):
                    msg = (
                        f"{self._source}: NVDEC returned {len(frames)} frames "
                        f"for {len(chunk)}"
                    )
                    raise RuntimeError(msg)
                # PyNvVideoCodec recycles its surfaces on the next call: copy first
                for j, f in enumerate(frames):
                    plan.nv12[j].copy_(torch.from_dlpack(f))
                outs.append(plan.transform(plan.nv12[: len(chunk)]))
        return outs[0] if len(outs) == 1 else torch.cat(outs)

    @override
    def __getitem__(self, indexes: int | Sequence[int]) -> Tensor:
        match indexes:
            case Sequence():
                idx = [int(i) for i in cast("Sequence[int]", indexes)]
                if self._index_transform is not None:
                    idx = [self._index_transform(i) for i in idx]
                uniq, inverse = _unique(idx)
                out = self._decode(uniq)
                if inverse != list(range(len(uniq))):
                    out = out[torch.tensor(inverse, device=out.device)]
                return out
            case _:
                i = int(cast("int", indexes))
                if self._index_transform is not None:
                    i = self._index_transform(i)
                return self._decode([i])[0]
