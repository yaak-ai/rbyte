"""Why TorchCodecVideoSource RGB is not a lens contract: measure it.

Decodes the same frames with torchcodec (CPU, and CUDA with --cuda) and with lens
(d12_v1 / d12_v1_720p, CPU reference on FFmpeg-decoded NV12), then compares
  1. full-resolution RGB: torchcodec vs lens's colour conversion of the same YUV,
  2. model input: torchcodec RGB -> torch bilinear 576x324 -> 256x144 vs lens,
and prints the mean / max absolute differences in u8 units.

    python examples/lens_sources/torchcodec_vs_lens.py VIDEO [--frames 0 100] [--cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lens
import numpy as np
import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase]
from lens.extract import decode_ffmpeg, probe
from torchcodec.decoders import VideoDecoder


# lens spec: NV12 BT.709 limited -> RGB8 at full resolution (colour conversion only)
def lens_identity_rgb(w: int, h: int) -> dict:
    return lens.load({
        "lens": 1,
        "input": {
            "format": "nv12",
            "size": [w, h],
            "matrix": "bt709",
            "range": "limited",
            "chroma": "nearest",
            "source": "decoded_yuv420",
        },
        "ops": [
            {"op": "resize", "size": [w, h], "filter": "nearest", "border": "image"}
        ],
        "output": {
            "dtype": "u8",
            "layout": "hwc",
            "norm": "none",
            "norm_impl": "exact_v1",
        },
    })


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.int() - b.int()).abs()
    return {"mae_u8": round(d.double().mean().item(), 3), "max_abs_u8": int(d.max())}


def main() -> None:  # ruff: ignore[too-many-locals]
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 50, 100, 150, 200])
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    p = probe(a.video)
    w, h = p["width"], p["height"]
    tmpl = {(1920, 1080): "d12_v1", (1280, 720): "d12_v1_720p"}[w, h]
    model = lens.Plan(
        lens.with_instance(
            lens.legacy_spec(tmpl), format="nv12", source="decoded_yuv420"
        ),
        pre_norm=True,
    )
    try:
        ident = lens.Plan(lens_identity_rgb(w, h))
    except lens.SpecError as e:  # spec grammar differs: skip the colour-only row
        ident = None
        sys.stderr.write(f"no colour-only spec: {e}\n")
    nv12 = {}
    for i in a.frames:
        nv12[i] = next(decode_ffmpeg(a.video, w, h, i, 1))
    yuv = np.stack([nv12[i] for i in a.frames])
    lens_model = torch.from_numpy(model.run_cpu(yuv))  # [n, 144, 256, 3]
    lens_rgb = torch.from_numpy(ident.run_cpu(yuv)) if ident else None

    for dev in ["cpu"] + (["cuda"] if a.cuda else []):
        tc = VideoDecoder(
            str(a.video), device=dev, dimension_order="NHWC", seek_mode="exact"
        )
        rgb = tc.get_frames_at(indices=a.frames).data.cpu()  # [n, h, w, 3] u8
        x = rgb.permute(0, 3, 1, 2).float()
        x = F.interpolate(
            x, size=(324, 576), mode="bilinear", align_corners=False, antialias=False
        )
        x = F.interpolate(
            x, size=(144, 256), mode="bilinear", align_corners=False, antialias=False
        )
        tc_model = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        row = {
            "video": a.video.name,
            "torchcodec_device": dev,
            "frames": len(a.frames),
            "model_input_vs_lens": stats(tc_model, lens_model),
        }
        if lens_rgb is not None:
            row["full_res_rgb_vs_lens"] = stats(rgb, lens_rgb)
        sys.stdout.write(json.dumps(row) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
