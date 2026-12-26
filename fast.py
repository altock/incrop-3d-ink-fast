"""Faster surface and ink steps for incrop_3d_ink.py, chosen with --speed.

    exact    the original 27 windows and arithmetic, without trips through the CPU or fixed pauses. Same output.
    fast     as exact, with the fused normalisation kernels that villa already ships but leaves off. Same windows;
             the arithmetic order differs, so a few sheets change.
    fastest  as fast, with 8 larger windows instead of 27. Different windows give different sheets in many cubes.

The model weights are the same in every mode. No mode reads anything outside the cube.

The window loop, blend and sign rule follow predict_surface in incrop_3d_ink.py. The kernels are villa's own
(dinovol_2.model.patch_encode_decode and vesuvius...winding_models.triton_kernels). normalise() is ported from
villa's vc_reader (transforms/shared/percentile.hpp and transforms/cpu/normalization.hpp at f182f60). villa is MIT,
Copyright (c) 2024 Vesuvius Challenge: see THIRD_PARTY_NOTICES.md.
"""
import bisect
import functools
import importlib
import math
from contextlib import contextmanager
from typing import NamedTuple

import numba
import numpy as np
import torch
import torch.nn.functional as F
from torch._prims_common import suggest_memory_format

SIDE = 256


class Mode(NamedTuple):
    """How the surface model is run. Windows start every `stride` voxels and are blended."""

    window: int
    stride: int
    fused: bool = False  # villa's fused normalisation kernels, with the decoder in channels-last layout
    rope_tokens: int | None = None  # keep the position spacing of a window this many tokens wide


MODES = {
    "exact": Mode(128, 64),
    "fast": Mode(128, 64, fused=True),
    "fastest": Mode(144, 112, fused=True, rope_tokens=16),  # 16 tokens = the 128-voxel window of training
}


def sized(mode, side):
    """`mode` for cubes of `side` voxels. Eight windows cover any size: each a whole number of 16-voxel tokens wide,
    and overlapping by at least 24 voxels."""
    window = 16 * -(-(side + 24) // 32)
    return mode._replace(window=window, stride=side - window)


# ---------------------------------------------------------------- surface model


def _channels_last(t):
    """`t` in channels_last_3d. A 1-channel tensor already counts as such to .contiguous(), so test the strides."""
    if suggest_memory_format(t) == torch.channels_last_3d:
        return t
    return torch.empty_like(t, memory_format=torch.channels_last_3d).copy_(t)


def _decoder_forward(decoder, ct, tokens, skips):
    """The decoder's own forward on channels-last inputs, which lets villa's fused GroupNorm kernels run."""
    skips = [_channels_last(skip) for skip in skips]
    return type(decoder).forward(decoder, _channels_last(ct), _channels_last(tokens), skips)


def _fixed_axes(module, tokens, shape):
    """Position coordinates with the spacing of a `tokens`-wide window, centred on the window."""
    device, dtype = module.periods.device, module.periods.dtype
    return [(torch.arange(0.5, size, device=device, dtype=dtype) - size / 2) / tokens + 0.5 for size in shape]


def fused_kernels_missing():
    """Why villa's fused kernels cannot run on this machine, or None. villa itself falls back without a word."""
    if not importlib.import_module("vesuvius.neural_tracing.winding_models.triton_kernels").HAS_TRITON:
        return "the triton package is missing"
    if torch.cuda.get_device_capability()[0] < 8:
        return "they need an NVIDIA GPU of the Ampere generation (RTX 30) or later"
    return None


def tune(model, mode):
    """Set the model up for `mode`. Call it once, right after loading: it is not meant to be undone."""
    if mode.fused:
        layers = importlib.import_module("dinovol_2.model.patch_encode_decode")
        embed = model.backbone.down_projection
        norms = [m for m in embed.modules() if isinstance(m, layers.LayerNormNd)]
        if not norms:
            raise RuntimeError("found no normalisation layers to speed up: use the villa commit in the README")
        for m in norms:
            m.backend = "triton"
        for m in embed.modules():
            if isinstance(m, layers.ConvDropoutNormReLU):  # the test its constructor makes, for the new backend
                m.fuse_norm_relu = (
                    isinstance(getattr(m, "norm", None), layers.LayerNormNd)
                    and isinstance(getattr(m, "nonlin", None), torch.nn.ReLU)
                    and not hasattr(m, "dropout")
                    and m.all_modules[-1] is m.nonlin
                )
        with torch.no_grad():
            for p in model.decoder.parameters():
                if p.ndim == 5:
                    p.data = p.data.to(memory_format=torch.channels_last_3d)
        model.decoder.forward = functools.partial(_decoder_forward, model.decoder)
    if mode.rope_tokens:
        rope = importlib.import_module("dinovol_2.model.rope")
        positions = [m for m in model.backbone.modules() if isinstance(m, rope._BaseRopePositionEmbedding)]
        if not positions or not hasattr(positions[0], "_normalized_axes"):
            raise RuntimeError("found no position code to keep to scale: use the villa commit in the README")
        for m in positions:
            m._normalized_axes = functools.partial(_fixed_axes, m, mode.rope_tokens)
    return model


def compile_models(surface_model, reader):
    """Let PyTorch compile both models. The first cube then takes longer, and values are rounded differently."""
    backbone = surface_model.backbone  # villa calls its forward_features(), which Module.compile() would leave as it is
    backbone.forward_features = torch.compile(backbone.forward_features, dynamic=False)
    surface_model.decoder.compile(dynamic=False)
    reader.model.compile(dynamic=False)


@torch.inference_mode()
def predict_surface(model, ct, to_centre, mode):
    """Recto surface probability and unit normal of one cube, with every window kept on the GPU."""
    size, starts = mode.window, range(0, SIDE - mode.window + 1, mode.stride)
    if starts[-1] != SIDE - size:
        raise ValueError(f"windows of {size} every {mode.stride} do not tile a {SIDE} cube")
    dev = ct.device
    band_sum = torch.zeros(SIDE, SIDE, SIDE, device=dev)
    weight_sum = torch.zeros_like(band_sum)
    normal_sum = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    ramp = torch.from_numpy(np.maximum(np.hanning(size), 0.05).astype(np.float32)).to(dev)
    weight = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None]
    for i, corner in enumerate(np.ndindex(*(len(starts),) * 3), 1):
        win = tuple(slice(starts[a], starts[a] + size) for a in corner)
        block = ct[win].contiguous()[None]  # the model's mean and std round differently on a strided view
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):  # as villa's predict()
            band, normal = model(block)
        band = band[0, 0].float().sigmoid()
        normal = normal[0].float().flip(0).contiguous()  # xyz -> zyx
        inward = (normal * to_centre[(slice(None), *win)]).sum(0)
        normal = normal * torch.where(inward < 0, -1.0, 1.0)
        band_sum[win] += band * weight
        normal_sum[(slice(None), *win)] += normal * band * weight
        weight_sum[win] += weight
        if dev.type == "cuda" and i % 3 == 0:
            torch.cuda.synchronize()  # keep the queue short, as the original does, but do not sleep
    return band_sum / weight_sum, F.normalize(normal_sum, dim=0)


@contextmanager
def deterministic():
    """Sum in a fixed order on the GPU, so two runs give the same bytes. Restores the previous setting."""
    before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])


# ---------------------------------------------------------------- reader input


def _percentile(value_at, count, percent):
    """NumPy's linear percentile of `count` sorted values, in vc_reader's order of operations."""
    q = percent / 100
    v = float(count) * q + (1 + q * -1.0) - 1
    if v >= float(count - 1):
        return value_at(count - 1)
    if v < 0:
        return value_at(0)
    j = int(math.floor(v))
    a, b, t = value_at(j), value_at(j + 1), v - j
    d = b - a
    return b - d * (1 - t) if t >= 0.5 else a + d * t


@numba.njit(cache=False)
def _square_sum(values, mean):
    total = 0.0
    for i in range(values.size):
        d = float(values[i]) - mean
        total += d * d
    return total


def _usable(scale):
    return math.isfinite(scale) and abs(scale) >= 1e-6


def _table(count, voxels):
    """Normalised value of each intensity 0..255, from the patch's histogram.

    `voxels()` returns the patch in vc_reader's order. It is needed only when more than half the voxels share one
    value, where vc_reader falls back to a standard deviation summed in that order.
    """
    upto = np.cumsum(count).tolist()
    total = upto[-1]

    def rank(k):
        return float(bisect.bisect_right(upto, k))

    low, high = _percentile(rank, total, 1.0), _percentile(rank, total, 99.0)
    clipped = [min(max(float(b), float(np.float32(low))), float(np.float32(high))) for b in range(256)]
    centre = _percentile(lambda k: clipped[bisect.bisect_right(upto, k)], total, 50)
    spread = sorted((abs(clipped[b] - centre), count[b]) for b in range(256) if count[b])
    spread_upto = np.cumsum([c for _, c in spread]).tolist()
    mad = _percentile(lambda k: spread[bisect.bisect_right(spread_upto, k)][0], total, 50)
    scale = 1.4826 * mad
    if not _usable(scale):
        mean = sum(b * c for b, c in enumerate(count)) / total
        deviation = math.sqrt(_square_sum(voxels(), mean) / total)
        scale = deviation if _usable(deviation) else (high - low) / 2 if _usable((high - low) / 2) else 1.0
    out = np.array([(v - centre) / scale for v in clipped], dtype=np.float64).astype(np.float32)
    out[~np.isfinite(out)] = 0
    return out


def normalise(patch):
    """villa's robust normalisation ("tifxyz_robust") of a (layers, H, W) patch, on the patch's own device.

    Bit-identical to normalize_flat_patch for whole numbers 0..255, which is what read_ink samples from a uint8 scan.
    Returns None for anything else, so that the caller can use villa's function.
    """
    index = patch.to(torch.int64)
    if not bool(((index.to(patch.dtype) == patch) & (patch >= 0) & (patch <= 255) & ~torch.signbit(patch)).all()):
        return None
    count = torch.bincount(index.flatten(), minlength=256).cpu().tolist()
    table = _table(count, lambda: index.permute(1, 2, 0).contiguous().to(torch.uint8).cpu().numpy().ravel())
    return torch.from_numpy(table).to(patch.device)[index]
