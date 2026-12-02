"""lens sources.

The contract-check tests need neither lens nor a GPU. The lens tests need the `lens`
package (yaak-ai/lens) and skip without it; the NVDEC tests also need CUDA and
PyNvVideoCodec.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from rbyte.streams.base import StreamSource
from rbyte.streams.lens import (
    LensContractError,
    LensFrameCacheSource,
    LensNvdecVideoSource,
    LensOutput,
    check_cache,
    expected_contracts,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "lens_sources" / "config"
YAAK_VIDEO = (
    Path(__file__).resolve().parent
    / "data/yaak/Niro098-HQ/2024-06-18--13-39-54/cam_front_left.pii.mp4"
)
HAS_LENS = importlib.util.find_spec("lens") is not None
needs_lens = pytest.mark.skipif(
    not HAS_LENS, reason="lens (yaak-ai/lens) not installed"
)


def _have_nvdec() -> bool:
    if not (HAS_LENS and torch.cuda.is_available()):
        return False
    if importlib.util.find_spec("PyNvVideoCodec") is None:
        return False
    try:
        import PyNvVideoCodec  # ruff: ignore[unused-import, import-outside-top-level]
    except (ImportError, OSError):
        return False
    return True


needs_nvdec = pytest.mark.skipif(
    not _have_nvdec(), reason="needs CUDA, PyNvVideoCodec, lens"
)
FAKE = hashlib.sha256(b"a contract").hexdigest()
OTHER = hashlib.sha256(b"another contract").hexdigest()


def _npy(a: np.ndarray) -> bytes:
    buf = BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def _load_npy(b: bytes) -> np.ndarray:
    return np.load(BytesIO(b))


def _fake_cache(
    d: Path, n: int = 4, contract: str = FAKE, **rec: object
) -> list[np.ndarray]:
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (6, 8, 3), dtype=np.uint8) for _ in range(n)]
    for i, f in enumerate(frames):
        (d / f"{i:06d}.npy").write_bytes(_npy(f))
    (d / "SPEC.json").write_text(
        json.dumps({"contract_sha256": contract, "frames": n, **rec})
    )
    return frames


def test_frame_cache_contract_ok(tmp_path: Path) -> None:
    d = tmp_path / "frames" / FAKE[:16]
    frames = _fake_cache(d)
    src = LensFrameCacheSource(
        path=d,
        contract_sha256=[OTHER, FAKE.upper()],
        decoder=_load_npy,
        frame_name="{:06d}.npy",
    )
    assert isinstance(src, StreamSource)
    assert src.contract_sha256 == FAKE
    batch = src[[2, 0, 2]]
    assert batch.dtype == torch.uint8
    assert batch.shape == (3, 6, 8, 3)
    assert torch.equal(batch[0], torch.from_numpy(frames[2]))
    assert torch.equal(batch, torch.stack([src[i] for i in (2, 0, 2)]))
    with pytest.raises(IndexError):
        src[4]


def test_frame_cache_contract_mismatch(tmp_path: Path) -> None:
    d = tmp_path / "c"
    _fake_cache(d)
    with pytest.raises(LensContractError, match="not the configured"):
        LensFrameCacheSource(path=d, contract_sha256=OTHER)


def test_frame_cache_needs_expectation_and_spec_json(tmp_path: Path) -> None:
    d = tmp_path / "c"
    _fake_cache(d)
    with pytest.raises(ValueError, match="never runs unchecked"):
        expected_contracts()
    with pytest.raises(ValueError, match="sha256"):
        expected_contracts(contract_sha256="abc")
    (d / "SPEC.json").unlink()
    with pytest.raises(LensContractError, match=r"no SPEC\.json"):
        check_cache(d, {FAKE}, allow_known_caches=False)
    with pytest.raises(FileNotFoundError):
        check_cache(tmp_path / "missing", {FAKE})


# with lens (CPU)


def _synthetic_uyvy(spec: dict, n: int, seed: int = 0) -> np.ndarray:
    w, h = spec["input"]["size"]
    return np.random.default_rng(seed).integers(16, 236, (n, h, w * 2), dtype=np.uint8)


def _write_png_cache(
    d: Path, spec: dict, rgb: np.ndarray, *, spec_json: bool = True
) -> None:
    from PIL import Image  # ruff: ignore[import-outside-top-level]

    d.mkdir(parents=True)
    for i, im in enumerate(rgb):
        Image.fromarray(im).save(d / f"{i:06d}.png")
    if spec_json:
        import lens.cache  # ruff: ignore[import-outside-top-level]

        lens.cache.write_spec_json(d, spec, frames=len(rgb))


@needs_lens
def test_frame_cache_lens_roundtrip(tmp_path: Path) -> None:
    import lens  # ruff: ignore[import-outside-top-level]

    spec = lens.legacy_spec("d12_v1")
    yuv = _synthetic_uyvy(spec, 3)
    rgb = lens.Plan(spec, pre_norm=True).run_cpu(yuv)
    want = lens.Plan(spec).run_cpu(yuv)  # what serving outputs for these frames
    d = tmp_path / "cam" / "frames" / lens.contract_sha256(spec)[:16]
    _write_png_cache(d, spec, rgb)

    src = LensFrameCacheSource(path=d, spec="d12_v1", output=LensOutput.NORMALIZED)
    out = src[[0, 1, 2]]
    assert out.dtype == torch.float32
    assert torch.equal(out, torch.from_numpy(want))  # bit-exact with serving
    assert torch.equal(
        LensFrameCacheSource(path=d, spec=spec)[1], torch.from_numpy(rgb[1])
    )

    with pytest.raises(LensContractError):  # same pixels, different contract
        LensFrameCacheSource(path=d, spec="d12_v1_720p")

    # a SPEC.json whose contract was edited no longer hashes to its digest
    rec = json.loads((d / "SPEC.json").read_text())
    rec["contract"]["ops"][1]["size"] = [512, 288]
    (d / "SPEC.json").write_text(json.dumps(rec))
    with pytest.raises(LensContractError, match="does not hash"):
        LensFrameCacheSource(path=d, spec="d12_v1")


@needs_lens
def test_frame_cache_known_pre_lens_cache(tmp_path: Path) -> None:
    import lens  # ruff: ignore[import-outside-top-level]

    spec = lens.legacy_spec("d12_v1")
    rgb = lens.Plan(spec, pre_norm=True).run_cpu(_synthetic_uyvy(spec, 2))
    d = tmp_path / "cam" / "frames" / "256x144_kit"
    _write_png_cache(d, spec, rgb, spec_json=False)

    for accepted in ("d12_v1", "d12_v1_720p", ["d12_v1", "d12_v1_720p"]):
        src = LensFrameCacheSource(path=d, spec=accepted)
        assert torch.equal(src[0], torch.from_numpy(rgb[0]))
    with pytest.raises(LensContractError, match="none of which"):
        LensFrameCacheSource(path=d, spec="carpernic_v1")
    other = tmp_path / "cam" / "frames" / "256x144"
    shutil.copytree(d, other)
    with pytest.raises(LensContractError, match="not a known lens cache"):
        LensFrameCacheSource(path=other, spec="d12_v1")


@needs_lens
def test_example_config_frame_cache(tmp_path: Path) -> None:
    import lens  # ruff: ignore[import-outside-top-level]

    spec = lens.legacy_spec("d12_v1")
    yuv = _synthetic_uyvy(spec, 2)
    label = lens.contract_sha256(spec)[:16]
    _write_png_cache(
        tmp_path / "job" / "cam_fork" / "frames" / label,
        spec,
        lens.Plan(spec, pre_norm=True).run_cpu(yuv),
    )
    with initialize_config_dir(version_base=None, config_dir=str(EXAMPLES)):
        cfg = compose(
            "frame_cache",
            overrides=[
                f"data_dir={tmp_path}",
                "job=job",
                f"cache_dir={label}",
                f"contract_sha256={lens.contract_sha256(spec)}",
            ],
        )
    src = instantiate(cfg.source)
    assert torch.equal(src[[0, 1]], torch.from_numpy(lens.Plan(spec).run_cpu(yuv)))

    with initialize_config_dir(version_base=None, config_dir=str(EXAMPLES)):
        cfg = compose(
            "frame_cache",
            overrides=[
                f"data_dir={tmp_path}",
                "job=job",
                f"cache_dir={label}",
                "lens=carpernic_v1",
            ],
        )
    with pytest.raises(
        Exception, match="is not the configured one"
    ):  # wrapped by Hydra
        instantiate(cfg.source)


# NVDEC tests (GPU only)


@needs_nvdec
def test_nvdec_source_matches_cpu_reference() -> None:
    import lens  # ruff: ignore[import-outside-top-level]
    from lens.extract import decode_ffmpeg  # ruff: ignore[import-outside-top-level]

    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg for the CPU reference decode")
    if YAAK_VIDEO.stat().st_size < 1 << 20:
        pytest.skip("git lfs data not checked out")
    # the yaak test video is 1920x1080 HEVC: d12_v1 applies as is
    spec = lens.with_instance(
        lens.legacy_spec("d12_v1"), format="nv12", source="decoded_yuv420"
    )
    indexes = [40, 3, 17, 3]
    ref_yuv = {
        i: next(decode_ffmpeg(YAAK_VIDEO, 1920, 1080, i, 1)) for i in set(indexes)
    }
    ref = lens.Plan(spec, pre_norm=True).run_cpu(
        np.stack([ref_yuv[i] for i in indexes])
    )

    src = LensNvdecVideoSource(
        source=YAAK_VIDEO, spec="d12_v1", output=LensOutput.RGB8, max_frames=2
    )
    assert src.contract_sha256 == lens.contract_sha256(spec)
    out = src[indexes]
    assert out.is_cuda
    assert out.dtype == torch.uint8
    assert torch.equal(out.cpu(), torch.from_numpy(ref))
    assert torch.equal(src[17].cpu(), torch.from_numpy(ref[2]))

    norm = LensNvdecVideoSource(source=YAAK_VIDEO, spec="d12_v1", selftest=False)
    assert torch.equal(
        norm[[3]].cpu(), torch.from_numpy(lens.Plan(spec).run_cpu(ref_yuv[3][None]))
    )
    with pytest.raises(LensContractError):
        LensNvdecVideoSource(
            source=YAAK_VIDEO,
            spec="d12_v1",
            contract_sha256=lens.contract_sha256(lens.legacy_spec("d12_v1_720p")),
        )
    with pytest.raises(LensContractError, match="spec input"):
        LensNvdecVideoSource(source=YAAK_VIDEO, spec="d12_v1_720p")[0]


# a two-level cache: the frames hold a prefix of the model's spec (lens.split), the tail
# (the remaining ops + normalisation) runs on load
CROP_SPEC = {
    "lens": 1,
    "input": {
        "format": "rgb8",
        "size": [1920, 1080],
        "matrix": "external",
        "range": "external",
        "chroma": "external",
        "source": "external_rgb8",
    },
    "ops": [
        {
            "op": "resize",
            "size": [576, 324],
            "filter": "pil_bilinear",
            "border": "image",
        },
        {
            "op": "resize",
            "size": [256, 256],
            "filter": "pil_bilinear",
            "border": "image",
            "box": [0, 2, 576, 322],
        },
    ],
    "output": {
        "dtype": "f32",
        "layout": "chw",
        "norm": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "norm_impl": "exact_v1",
    },
}


@needs_lens
def test_prefix_cache_runs_the_tail_on_load(tmp_path: Path) -> None:
    import lens  # ruff: ignore[import-outside-top-level]
    import lens.cache  # ruff: ignore[import-outside-top-level]

    frames = np.random.default_rng(3).integers(
        0, 256, (2, 1080, 1920, 3), dtype=np.uint8
    )
    split = lens.split(CROP_SPEC, 1)
    prefix = split.prefix_plan().run_cpu(
        frames
    )  # [2, 324, 576, 3]: what the cache stores
    d = tmp_path / "cam" / "frames" / split.prefix_contract_sha256[:16]
    _write_png_cache(d, CROP_SPEC, prefix, spec_json=False)
    lens.cache.write_prefix_record(d, split, frames=len(prefix))

    src = LensFrameCacheSource(path=d, spec=CROP_SPEC, output=LensOutput.NORMALIZED)
    assert src.split.at == 1
    full = lens.Plan(lens.validate(CROP_SPEC)).run_cpu(frames)
    assert torch.equal(src[[0, 1]], torch.from_numpy(full))  # == the whole chain
    assert torch.equal(src[1], torch.from_numpy(full[1]))
    assert torch.equal(
        LensFrameCacheSource(path=d, spec=CROP_SPEC)[0], torch.from_numpy(prefix[0])
    )

    # another tail on the same cache: no crop, 400x224 (retrain only, no re-extraction)
    wide = json.loads(json.dumps(CROP_SPEC))
    wide["ops"][1] = {
        "op": "resize",
        "size": [400, 224],
        "filter": "pil_bilinear",
        "border": "image",
    }
    out = LensFrameCacheSource(path=d, spec=wide, output=LensOutput.NORMALIZED)[0]
    assert tuple(out.shape) == (3, 224, 400)

    # a model whose prefix differs (another first resize) is refused
    other = json.loads(json.dumps(CROP_SPEC))
    other["ops"][0]["size"] = [640, 360]
    other["ops"][1]["box"] = [0, 2, 640, 358]
    with pytest.raises(LensContractError, match="re-extract"):
        LensFrameCacheSource(path=d, spec=other)
