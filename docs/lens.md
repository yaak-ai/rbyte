# lens sources

[lens](https://github.com/yaak-ai/lens) is a single camera preprocessing transform
for training and serving. A lens spec is a plain YAML/JSON config node with no
`_target_`. Its *contract*, identified by `contract_sha256`, defines exactly the
tensor the model sees. That covers the colour conversion, remap, crop, resize filter,
pad, flip and normalisation. rbyte has two stream sources that produce that tensor
for training. Both check the contract, so a model cannot be trained by accident on
frames made with a different transform than the one it will be served with.

| source                                    | reads                                                                                  | runs on      | output                                                            |
| ----------------------------------------- | -------------------------------------------------------------------------------------- | ------------ | ----------------------------------------------------------------- |
| `rbyte.streams.lens.LensFrameCacheSource` | a lens frame cache: `<camera>/frames/<contract_sha256[:16]>/{i:06d}.png` + `SPEC.json` | CPU          | `rgb8` (uint8 HWC, as cached) or `normalized` (the spec's tensor) |
| `rbyte.streams.lens.LensNvdecVideoSource` | the video, with NVDEC (PyNvVideoCodec, NV12 in device memory) and the lens CUDA plan   | `cuda:<gpu>` | the same                                                          |

For the same video, both sources produce the same bytes. H.264 and HEVC decoding is
bit-exact, and lens's CPU and CUDA kernels are bit-identical. The tests check this:
`tests/test_lens_sources.py::test_nvdec_source_matches_cpu_reference`.

## Install

```bash
uv sync --extra lens-cache                # Pillow, for the PNG cache
uv sync --extra lens-nvdec                # PyNvVideoCodec (Linux, NVIDIA driver with NVDEC)
uv pip install "yaak-lens @ git+https://github.com/yaak-ai/lens@b7f80a62f3f81fd142c0e1470811f1b03b08c6ac"
```

The revision is the one every lens consumer pins (coppernic, rmind, data): bump all
together, to the release tag once lens is reviewed. `lens` is not yet declared as an extra because the package is private: CI's
dependency token cannot fetch it. The sources import `lens` and `PyNvVideoCodec`
lazily, so only the configs that use them need them installed.

## Config

The spec is a config node from the lens package. lens ships every template and
example as `spec/hydra/lens/<name>.yaml`. Only the source is instantiated (see
`examples/lens_sources/config/`):

```yaml
defaults:
  - lens: d12_v1
  - _self_
hydra:
  searchpath: [pkg://lens._spec.hydra]

source:
  _target_: rbyte.streams.lens.LensFrameCacheSource
  path: ${data_dir}/${job}/${camera}/frames/${cache_dir}
  spec: ${lens}                  # or a template name: d12_v1
  contract_sha256: null          # optional: the checkpoint's digest(s)
  output: normalized
```

`spec` can be one spec or a list, and `contract_sha256` can be one digest or a list.
A list matters when a dataset mixes input sizes. The input size is part of the
contract, so `d12_v1` (1920x1080) and `d12_v1_720p` (1280x720) have different
digests. (lens revisions before 346ac01 lacked the `__init__.py` package markers, so Hydra
warned that `pkg://lens._spec.hydra` "is not available"; the pinned revision has them.)

## Contract checks

`LensFrameCacheSource` checks the cache when it is constructed:

- With `SPEC.json`, the cache's `contract_sha256` must be one of the configured
  digests. When lens is installed, the recorded `contract` must also hash to that
  digest.
- Without `SPEC.json`, only caches listed in `lens.cache.KNOWN_CACHES` are accepted.
  These caches were made before lens and lens verified them byte-identical to its
  templates, for example `256x144_kit` = `d12_v1` / `d12_v1_720p`. Such a cache is
  accepted when one of its templates is configured. It covers several templates, so
  this check cannot tell 1080p and 720p jobs apart.
- In every other case the source raises `LensContractError`.

`LensNvdecVideoSource` sets the spec's input instance to `nv12` / `nvdec_nv12`. This
leaves the contract unchanged. The source checks that the contract is one of
`contract_sha256` (if given) and that the video size equals the spec's input size.
On first use in a process it also runs lens's golden self-test and its plan check
(CPU == GPU, bit for bit), unless `selftest: false`.

## Two-level caches (prefix + tail)

A frame cache can hold a *prefix* of the model's spec: the input and its first ops as RGB8
(`lens.split(spec, at=k)`, written with `lens.cache.write_prefix_record`; its SPEC.json says
`stage: prefix_rgb8`). Give `LensFrameCacheSource` the model's full `spec`: it checks that the
cache holds a prefix of it (`lens.cache.assert_prefix_cache`) and, with `output: normalized`, runs
the tail (the remaining ops and the normalisation) on load. The result equals the whole chain bit
for bit, because every lens op rounds to u8.

So a change to the cheap end of the chain (crop, final size, aspect) needs no new frames, as long
as the prefix is unchanged; `python -m lens diff old.yaml new.yaml --cache-at k` says so. A model
whose prefix differs is refused ("re-extract").

```yaml
_target_: rbyte.streams.lens.LensFrameCacheSource
path: ${job}/cam_front_left/frames/<prefix contract_sha256[:16]>
spec: ${preprocess.spec}   # the model's full spec
output: normalized
```

## Direct video: throughput and placement

- NVDEC is the bottleneck. One decoder already saturates it on an RTX 4090, so extra
  DataLoader workers on the same GPU do not help. Scale across GPUs instead
  (`gpu: <ordinal>`).
- Short-GOP encodes decode much faster than long-GOP exports with B-frames, because
  random clip access has to decode from the previous keyframe. Measured numbers are
  in the PR that added these sources.
- The decoder and the CUDA plan are created lazily, once per process. The prepared
  plan is shared by all sources with the same spec and GPU, so the self-test runs
  once per process. At most `max_open_decoders` decoders are kept open, and the
  least recently used one is closed first.
- CUDA does not survive `fork`. Use `num_workers=0`, or the `spawn` / `forkserver`
  start method.
- PyNvVideoCodec drops duplicate indexes in a batch request and reuses its output
  surfaces on the next call. The source deduplicates, sorts, and copies each frame
  out before the next call. Callers can pass any index order, with repeats.

## Why `TorchCodecVideoSource` is not a lens source

`TorchCodecVideoSource` is unchanged. Its RGB is not a lens contract:

1. **Colour conversion.** torchcodec converts YUV to RGB with FFmpeg's swscale on
   CPU, and with its own conversion on CUDA. It does this at full resolution, using
   the colour metadata of the stream. Untagged streams (no matrix or range tags) fall
   back to the decoder default, so the result can use a different matrix and rounding
   than the camera chain. lens converts with the matrix, range and chroma siting that
   the spec states, in integer or explicitly rounded arithmetic.
1. **Resize.** torchcodec's `Resize` transform (swscale) and torch's `interpolate`
   use different filters, phase conventions and rounding than both the legacy
   serving kernels and lens's Pillow-exact filters.
1. **No contract.** Nothing ties a TorchCodec config to what serving computes. The
   model can silently train on different pixels than it is served with.

`examples/lens_sources/torchcodec_vs_lens.py` measures the gap on a video. It
reports full-resolution RGB against lens's colour conversion of the same YUV, and the
model input (torchcodec RGB, then torch bilinear to 576x324 and 256x144) against the
`d12_v1` template.

## Benchmark

```bash
python examples/lens_sources/benchmark_sources.py video --data <root> --jobs <job> ... [--cameras ...] [--video-root <other encodes>] [--compare-cache 20 --output rgb8]
python examples/lens_sources/benchmark_sources.py cache --data <root> --jobs <job> ... --workers 0 4 8
```

The script reports samples/s and latency. For video runs it also reports the GPU
memory of the process (from nvidia-smi and torch), and with `--compare-cache` the
MAE of the decoded frames against the PNG cache. A sample is `--length` frames
spaced `--step` raw frames apart, from one or more cameras.
