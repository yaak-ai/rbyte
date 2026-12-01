"""Benchmark the lens frame sources on clips of D12-style datasets.

A sample = ``length`` frames ``step`` raw frames apart (D12: 6 frames at step 6 =
5 Hz) at a random start, from one camera (``--cameras cam_fork``) or several (one
source per camera, same index). Sources:

- ``cache``: LensFrameCacheSource over <data>/<job>/<cam>/frames/<cache_dir> (PNG,
  CPU), in-process and through a fork DataLoader with ``--workers`` workers
- ``video``: LensNvdecVideoSource over <video_root>/<job>/<cam>/video.mp4 (NVDEC +
  lens CUDA)

Prints one JSON line per run (samples/s, latency percentiles, GPU memory of this
process from nvidia-smi and torch) and, with ``--compare-cache``, the MAE of the
video frames against the cache (0 for the video the cache was made from).

    python examples/lens_sources/benchmark_sources.py video --jobs J1 J2 ...
    python examples/lens_sources/benchmark_sources.py cache --workers 0 8 --jobs J1 ...
"""

# ruff: file-ignore[suspicious-non-cryptographic-random-usage, suspicious-subprocess-import, start-process-with-partial-path, complex-structure, too-many-arguments, too-many-locals, too-many-statements, too-many-positional-arguments]

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from rbyte.streams.lens import LensFrameCacheSource, LensNvdecVideoSource, LensOutput


def template(video: Path) -> str:
    import PyNvVideoCodec as nvc  # ruff: ignore[camelcase-imported-as-lowercase, import-outside-top-level]

    md = nvc.CreateDemuxer(str(video))  # ty: ignore
    return {(1920, 1080): "d12_v1", (1280, 720): "d12_v1_720p"}[md.Width(), md.Height()]


def emit(row: dict) -> None:
    sys.stdout.write(json.dumps(row) + "\n")
    sys.stdout.flush()


def gpu_mem_mib() -> int | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in out.splitlines():
        pid, mem = (x.strip() for x in line.split(","))
        if int(pid) == os.getpid():
            return int(mem)
    return None


class Clips(Dataset):
    def __init__(
        self,
        sources: list[list],
        lengths: list[int],
        n: int,
        length: int,
        step: int,
        seed: int,
    ) -> None:
        rng = random.Random(seed)
        span = (length - 1) * step
        self.items = []
        for _ in range(n):
            j = rng.randrange(len(sources))
            s = rng.randrange(0, lengths[j] - span)
            self.items.append((j, list(range(s, s + span + 1, step))))
        self.sources = sources

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> torch.Tensor:
        j, idx = self.items[index]
        return torch.stack([src[idx] for src in self.sources[j]])


def run(ds: Clips, workers: int, warmup: int = 5) -> dict:
    lat = []
    if workers == 0:
        for cams in ds.sources:  # open every decoder / plan before timing
            for src in cams:
                src[0]
        for k in range(warmup):
            ds[k]
        t0 = time.perf_counter()
        for k in range(len(ds)):
            t = time.perf_counter()
            x = ds[k]
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            lat.append(time.perf_counter() - t)
        wall = time.perf_counter() - t0
    else:
        dl = DataLoader(
            ds,
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="fork",
            prefetch_factor=4,
        )
        it = iter(dl)
        for _ in range(min(warmup * workers, len(ds) // 4)):
            next(it)
        n = 0
        t0 = time.perf_counter()
        for _ in it:
            n += 1
        wall = time.perf_counter() - t0
        return {"samples_per_s": round(n / wall, 1), "samples": n}
    lat.sort()
    return {
        "samples_per_s": round(len(lat) / wall, 1),
        "p50_ms": round(lat[len(lat) // 2] * 1e3, 2),
        "p95_ms": round(lat[int(len(lat) * 0.95)] * 1e3, 2),
        "samples": len(lat),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "video"])
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--cameras", nargs="+", default=["cam_fork"])
    ap.add_argument(
        "--data", type=Path, required=True, help="<job>/<camera>/ dirs (video, frames)"
    )
    ap.add_argument("--video-root", type=Path, help="default: --data")
    ap.add_argument("--cache-dir", default="256x144_kit")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--length", type=int, default=6)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--workers", type=int, nargs="+", default=[0])
    ap.add_argument("--output", default="normalized", choices=["normalized", "rgb8"])
    ap.add_argument(
        "--compare-cache", type=int, default=0, help="samples to compare against cache"
    )
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    a.video_root = a.video_root or a.data

    sources, lengths = [], []
    for job in a.jobs:
        cams = []
        for cam in a.cameras:
            video = a.video_root / job / cam / "video.mp4"
            tmpl = template(a.data / job / cam / "video.mp4")
            if a.mode == "cache":
                cams.append(
                    LensFrameCacheSource(
                        path=a.data / job / cam / "frames" / a.cache_dir,
                        spec=tmpl,
                        output=LensOutput(a.output),
                    )
                )
            else:
                cams.append(
                    LensNvdecVideoSource(
                        source=video, spec=tmpl, gpu=a.gpu, output=LensOutput(a.output)
                    )
                )
        sources.append(cams)
        n = sum(
            1
            for _ in (
                a.data / job / a.cameras[0] / f"frame_info_{a.cameras[0]}.txt"
            ).open()
        )
        lengths.append(n)

    ds = Clips(sources, lengths, a.samples, a.length, a.step, seed=0)
    base = {
        "mode": a.mode,
        "label": a.label,
        "jobs": len(a.jobs),
        "cameras": len(a.cameras),
        "length": a.length,
        "step": a.step,
        "output": a.output,
    }
    if a.mode == "video":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(a.gpu)
    for w in a.workers:
        t0 = time.perf_counter()
        r = run(ds, w)
        r.update(base, workers=w, wall_s=round(time.perf_counter() - t0, 1))
        if a.mode == "video":
            r["gpu_mem_mib_process"] = gpu_mem_mib()
            r["torch_max_allocated_mib"] = round(
                torch.cuda.max_memory_allocated(a.gpu) / 2**20, 1
            )
        emit(r)

    if a.compare_cache:
        rgb: dict = {}

        def pair(job: str, cam: str) -> tuple:
            if (job, cam) not in rgb:
                tmpl = template(a.data / job / cam / "video.mp4")
                rgb[job, cam] = (
                    LensNvdecVideoSource(
                        source=a.video_root / job / cam / "video.mp4",
                        spec=tmpl,
                        gpu=a.gpu,
                        output=LensOutput.RGB8,
                    ),
                    LensFrameCacheSource(
                        path=a.data / job / cam / "frames" / a.cache_dir, spec=tmpl
                    ),
                )
            return rgb[job, cam]

        diffs, maxabs, frames = [], 0, 0
        for k in range(a.compare_cache):
            j, idx = ds.items[k]
            for cam in a.cameras:
                video, cache = pair(a.jobs[j], cam)
                d = (video[idx].cpu().int() - cache[idx].int()).abs()
                diffs.append(d.double().mean().item())
                maxabs = max(maxabs, int(d.max()))
                frames += len(idx)
        emit({
            **base,
            "compare_cache_frames": frames,
            "mae_u8": round(sum(diffs) / len(diffs), 4),
            "max_abs_u8": maxabs,
        })


if __name__ == "__main__":
    main()
