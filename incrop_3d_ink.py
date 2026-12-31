#!/usr/bin/env python3
"""Mesh-free 3D ink detection inside small CT crops of Herculaneum scrolls (8-9.4 um scans).

Each cube, 256^3 or up to 2.5 mm, is handled on its own (--method lift works differently, see ink3d_lift.py):
  CT -> recto surface and normals (atlas-mini-h-allowed) -> separate sheets -> flatten 17 layers
     -> 2D ink reader (reader-v3) -> write the ink back onto the recto side of each sheet in 3D.
No mesh or segmentation is read. The only thing shared between cubes is the scroll centre (umbilicus), which is
estimated from the predicted surface normals unless you pass --umbilicus.

Examples:
  python incrop_3d_ink.py --volume scroll.zarr --origin 13568 2432 2304 --origin 13568 2432 2432 --out out/
  python incrop_3d_ink.py --volume scroll.zarr --z-range 13568 14080 --umbilicus umbilicus.json --out out/
"""
import os

for _name in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "6")  # must be set before numpy, torch and numba load

import argparse
import ctypes
import gc
import hashlib
import heapq
import itertools
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

import fast
import fetch_weights
import ink3d_lift

SIDE = 256  # cube edge in voxels: 2.21 mm at 8.64 um, 2.40 mm at 9.366 um
PATCH = 384  # reader input size in pixels
LAYERS = np.arange(-8, 9)  # 17 layers along the recto normal, outer to inner
MIN_AREA = 3000  # smallest sheet kept, in pixels
BAND = 0.5  # surface probability threshold
LINK = 1.2  # largest height mismatch (voxels) when joining neighbouring columns into a sheet
SLAB = np.arange(-1, 2.01, 0.5)  # ink is written from 1 voxel outside to 2 voxels inside the surface
HERE = Path(__file__).resolve().parent
dev = torch.device("cuda")  # set from --device in main()
_ticks = 0
_pause = 0.04  # seconds; main() sets it to 0 for the faster modes


def breathe():
    """Drain the GPU queue every third sub-window. Keeps Windows/WSL from resetting the driver; no effect on results."""
    global _ticks
    _ticks += 1
    if dev.type == "cuda" and _ticks % 3 == 0:
        torch.cuda.synchronize()
        time.sleep(_pause)


# ---------------------------------------------------------------- models


def load_reader(path):
    """The 2D ink reader, loaded with villa's own checkpoint loader."""
    from vesuvius.ink_detection.inference.infer import configure_single_model

    if sha256(path) != fetch_weights.FILES["reader-v3.pth"][1]:
        print(f"warning: {path} is not the reader-v3.pth that this tool was tested with", flush=True)
    torch.load(path, map_location="cpu", weights_only=True)  # raises if the file holds code, which villa's loader runs
    reader = configure_single_model(Path(path), amp_dtype="auto")
    reader.model.to(dev)
    return reader


def load_surface_model(weights, backbone=None):
    """atlas-mini-h-allowed on the DINOvol backbone saved by fetch_weights.py.

    With `backbone=None`, villa downloads the full 2.6 GB DINOvol checkpoint instead.
    """
    from safetensors.torch import load_file
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import AtlasMiniH

    model = AtlasMiniH(load_base_backbone=backbone is None)
    if backbone is not None:
        model.backbone.load_state_dict(torch.load(backbone, weights_only=True), strict=True)
    missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
    if unexpected or any(k.startswith("decoder.") for k in missing):
        raise ValueError(f"surface weights do not fit: missing {missing}, unexpected {unexpected}")
    return model.eval().to(dev)


# ---------------------------------------------------------------- surface


def sample(volume, points):
    """Trilinear sample of a (K,) Z, Y, X tensor at (..., 3) zyx points; zero outside the cube."""
    vol = volume if volume.ndim == 4 else volume[None]
    size = torch.tensor(vol.shape[1:], device=dev, dtype=torch.float32)
    grid = (2 * points / (size - 1) - 1).flip(-1)
    out = F.grid_sample(vol[None].float(), grid.reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros")
    out = out[0].reshape(vol.shape[0], *points.shape[:-1])
    out = out * ((points >= 0) & (points <= size - 1)).all(-1)
    return out if volume.ndim == 4 else out[0]


@torch.inference_mode()
def predict_surface(model, ct, to_centre):
    """Recto surface probability and unit normal (zyx, pointing to the scroll centre) for one cube.

    The 27 windows run one at a time on purpose: batching changed final ink values by up to 0.76.
    """
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import predict

    band_sum = torch.zeros(SIDE, SIDE, SIDE, device=dev)
    weight_sum = torch.zeros_like(band_sum)
    normal_sum = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    ramp = torch.from_numpy(np.maximum(np.hanning(128), 0.05).astype(np.float32)).to(dev)
    weight = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None]
    raw = ct.cpu().numpy().astype(np.uint8)
    for corner in np.ndindex(3, 3, 3):
        win = tuple(slice(64 * a, 64 * a + 128) for a in corner)
        band, normal = predict(model, raw[win])
        band = torch.from_numpy(band).to(dev)
        normal = torch.from_numpy(normal[::-1].copy()).to(dev)  # xyz -> zyx
        inward = (normal * to_centre[(slice(None), *win)]).sum(0)
        normal = normal * torch.where(inward < 0, -1.0, 1.0)
        band_sum[win] += band * weight
        normal_sum[(slice(None), *win)] += normal * band * weight
        weight_sum[win] += weight
        breathe()
    return band_sum / weight_sum, F.normalize(normal_sum, dim=0)


def estimate_centre(model, read_cube, origins):
    """Scroll centre (y, x): least-squares meeting point of the predicted surface normals, one 128^3 window per cube.

    The sign of a normal cancels out, so no earlier guess is needed. It needs cubes that see the scroll from clearly
    different directions: check `conditioning` (near 1 is good) and that the two split halves agree.
    """
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import predict

    lhs, rhs, count = np.zeros((2, 2, 2)), np.zeros((2, 2)), 0
    rng = np.random.default_rng(0)
    for i, origin in enumerate(origins):
        band, normal = predict(model, read_cube(origin)[64:192, 64:192, 64:192])
        breathe()
        idx = np.argwhere(band > BAND)
        if not len(idx):
            continue
        idx = idx[rng.choice(len(idx), min(2000, len(idx)), replace=False)]
        direction = normal[::-1][1:, idx[:, 0], idx[:, 1], idx[:, 2]].T.astype(np.float64)
        length = np.linalg.norm(direction, axis=1)
        keep = length > 0.5
        direction = direction[keep] / length[keep, None]
        points = (idx[keep] + 64 + np.array(origin))[:, 1:].astype(np.float64)
        project = np.eye(2) - direction[:, :, None] * direction[:, None]
        lhs[i % 2] += project.sum(0)
        rhs[i % 2] += (project @ points[:, :, None]).sum(0)[:, 0]
        count += int(keep.sum())
    if np.linalg.matrix_rank(lhs.sum(0)) < 2:
        raise SystemExit("No usable surface in these cubes: pass --umbilicus.")
    halves = [np.linalg.solve(a, b).tolist() if np.linalg.matrix_rank(a) == 2 else None for a, b in zip(lhs, rhs)]
    return dict(
        centre_yx=np.linalg.solve(lhs.sum(0), rhs.sum(0)).tolist(),
        method="least-squares intersection of predicted surface normals, no mesh",
        points=count,
        conditioning=float(np.linalg.cond(lhs.sum(0))),
        split_half_centres=halves,
    )


@nb.njit(cache=True)
def link(height, peak, slope_r, slope_c, count, step, tol):
    """Grow sheets over columns, strongest peaks first. A neighbour joins if its height fits the local slope.
    Each sheet has at most one height per column, so two sheets can never merge into one."""
    rows, cols, depth = height.shape
    label = -np.ones((rows, cols, depth), np.int32)
    order = np.argsort(-peak.ravel())
    current = 0
    taken = -np.ones((rows, cols), np.int32)
    for s in order:
        if peak.ravel()[s] <= 0:
            break
        r, c, k = s // (cols * depth), (s // depth) % cols, s % depth
        if label[r, c, k] >= 0:
            continue
        heap = [(0.0, r, c, k)]
        while heap:
            _, r, c, k = heapq.heappop(heap)
            if label[r, c, k] >= 0 or taken[r, c] == current:
                continue
            label[r, c, k] = current
            taken[r, c] = current
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = r + dr, c + dc
                if a < 0 or b < 0 or a >= rows or b >= cols or taken[a, b] == current:
                    continue
                for j in range(count[a, b]):
                    if label[a, b, j] >= 0:
                        continue
                    rise_r = dr * (slope_r[r, c, k] + slope_r[a, b, j])
                    rise_c = dc * (slope_c[r, c, k] + slope_c[a, b, j])
                    slope = 0.5 * (rise_r + rise_c)
                    miss = abs(height[a, b, j] - height[r, c, k] - slope * step)
                    if miss < tol:
                        heapq.heappush(heap, (miss, a, b, j))
        current += 1
    return label, current


@torch.inference_mode()
def split_sheets(band, normal):
    """Split the surface band into sheets. Returns points, recto normals and a valid mask, each (sheets, 384, 384).
    Rows follow +z, as in published segment renders. Returns None if no sheet is large enough."""
    if not (band > BAND).any():
        return None
    up = F.normalize(normal[:, band > BAND].mean(1), dim=0)  # mean recto direction: heights are measured along it
    z = torch.tensor([1.0, 0, 0], device=dev)
    d_row = F.normalize(z - (z @ up) * up, dim=0)
    d_col = torch.linalg.cross(d_row.flip(0), -up.flip(0)).flip(0)
    grid = torch.from_numpy(np.arange(PATCH) - (PATCH - 1) / 2).float().to(dev)
    mid, step = (SIDE - 1) / 2, 2
    heights = torch.arange(-200.0, 201.0, device=dev)
    n_h = len(heights)

    # surface probability along columns parallel to `up`, peaks refined with a parabola
    coarse = grid[::step] + 0.5
    base = mid + coarse[:, None, None] * d_row + coarse[None, :, None] * d_col
    column = torch.stack([sample(band, base + h * up) for h in heights], -1)
    column = F.avg_pool1d(column.reshape(-1, 1, n_h), 3, 1, 1).reshape(column.shape)
    highest = F.max_pool1d(column.reshape(-1, 1, n_h), 7, 1, 3).reshape(column.shape)
    is_peak = (column == highest) & (column > BAND * 0.8)
    is_peak[..., [0, -1]] = False
    value, idx = torch.topk(column * is_peak, 24, dim=-1)
    before = torch.gather(column, -1, (idx - 1).clamp(min=0))
    after = torch.gather(column, -1, (idx + 1).clamp(max=n_h - 1))
    offset = (0.5 * (before - after) / (before - 2 * value + after).clamp(max=-1e-6)).clamp(-0.5, 0.5)
    height = heights[idx] + offset

    local = sample(normal, base[:, :, None] + height[..., None] * up)
    along = (local * up[:, None, None, None]).sum(0).clamp(min=0.2)
    slope_r = -(local * d_row[:, None, None, None]).sum(0) / along
    slope_c = -(local * d_col[:, None, None, None]).sum(0) / along
    arrays = [t.cpu().numpy().astype(np.float32) for t in (height, value, slope_r, slope_c)]
    label, _ = link(*arrays, (value > 0).sum(-1).cpu().numpy(), float(step), LINK)
    height = height.cpu().numpy()

    points, normals, masks = [], [], []
    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    for sheet in ids[sizes * step * step >= MIN_AREA]:
        hit = label == sheet
        found = hit.any(-1)
        h = np.where(hit, height, 0).sum(-1)
        weight = ndi.gaussian_filter(found.astype(np.float32), 2)
        smooth = ndi.gaussian_filter(h * found, 2) / np.maximum(weight, 1e-3)
        filled = ndi.binary_closing(np.pad(found, 4), iterations=3)[4:-4, 4:-4] & (weight > 0.15)
        smooth = torch.from_numpy(smooth[None, None]).float().to(dev)
        smooth = F.interpolate(smooth, size=(PATCH, PATCH), mode="bilinear", align_corners=False)[0, 0]
        mask = torch.from_numpy(filled[None, None].astype(np.float32)).to(dev)
        mask = F.interpolate(mask, size=(PATCH, PATCH), mode="nearest")[0, 0] > 0
        g_row, g_col = torch.gradient(smooth, dim=0)[0], torch.gradient(smooth, dim=1)[0]
        pts = mid + grid[:, None, None] * d_row + grid[None, :, None] * d_col + smooth[..., None] * up
        nrm = F.normalize(up - g_row[..., None] * d_row - g_col[..., None] * d_col, dim=-1)
        mask &= ((pts >= 0) & (pts <= SIDE - 1)).all(-1)
        points.append(pts)
        normals.append(nrm)
        masks.append(mask)
    return (torch.stack(points), torch.stack(normals), torch.stack(masks)) if points else None


@torch.inference_mode()
def split_sheets_fast(band, normal, batch=64):
    """split_sheets with the same arithmetic in fewer steps: the same bits, sooner.

    Heights are sampled `batch` at a time, and only where the columns can meet the cube. Every sheet's columns are
    looked up in one sorted list instead of a search through all heights per sheet.
    """
    if not (band > BAND).any():
        return None
    up = F.normalize(normal[:, band > BAND].mean(1), dim=0)
    z = torch.tensor([1.0, 0, 0], device=dev)
    d_row = F.normalize(z - (z @ up) * up, dim=0)
    d_col = torch.linalg.cross(d_row.flip(0), -up.flip(0)).flip(0)
    grid = torch.from_numpy(np.arange(PATCH) - (PATCH - 1) / 2).float().to(dev)
    mid, step = (SIDE - 1) / 2, 2
    heights = torch.arange(-200.0, 201.0, device=dev)
    n_h = len(heights)

    coarse = grid[::step] + 0.5
    base = mid + coarse[:, None, None] * d_row + coarse[None, :, None] * d_col
    # along `up` from the middle, the cube ends before this, unless the normals cancel out and `up` is no direction
    reach = mid * up.abs().sum() + 2 if up.norm() > 0.99 else torch.inf
    column = torch.zeros(*base.shape[:2], n_h, device=dev)
    for part in torch.nonzero(heights.abs() <= reach)[:, 0].split(batch):
        column[..., part] = sample(band, base + heights[part][:, None, None, None] * up).permute(1, 2, 0)
    column = F.avg_pool1d(column.reshape(-1, 1, n_h), 3, 1, 1).reshape(column.shape)
    highest = F.max_pool1d(column.reshape(-1, 1, n_h), 7, 1, 3).reshape(column.shape)
    is_peak = (column == highest) & (column > BAND * 0.8)
    is_peak[..., [0, -1]] = False
    value, idx = torch.topk(column * is_peak, 24, dim=-1)
    before = torch.gather(column, -1, (idx - 1).clamp(min=0))
    after = torch.gather(column, -1, (idx + 1).clamp(max=n_h - 1))
    offset = (0.5 * (before - after) / (before - 2 * value + after).clamp(max=-1e-6)).clamp(-0.5, 0.5)
    height = heights[idx] + offset

    local = sample(normal, base[:, :, None] + height[..., None] * up)
    along = (local * up[:, None, None, None]).sum(0).clamp(min=0.2)
    slope_r = -(local * d_row[:, None, None, None]).sum(0) / along
    slope_c = -(local * d_col[:, None, None, None]).sum(0) / along
    arrays = [t.cpu().numpy().astype(np.float32) for t in (height, value, slope_r, slope_c)]
    label, count = link(*arrays, (value > 0).sum(-1).cpu().numpy(), float(step), LINK)
    height = height.cpu().numpy()

    r, c, k = np.nonzero(label >= 0)
    sheet = label[r, c, k]
    sizes = np.bincount(sheet, minlength=count)
    kept = np.flatnonzero(sizes * step * step >= MIN_AREA)
    if not len(kept):
        return None
    members = np.split(np.argsort(sheet, kind="stable"), np.cumsum(sizes)[:-1])
    smooth, filled = (np.empty((len(kept), 1, *label.shape[:2]), np.float32) for _ in range(2))
    for i, s in enumerate(kept):
        at = r[members[s]], c[members[s]]
        found, h = np.zeros(label.shape[:2], bool), np.zeros(label.shape[:2], height.dtype)
        found[at], h[at] = True, height[(*at, k[members[s]])]
        weight = ndi.gaussian_filter(found.astype(np.float32), 2)
        smooth[i, 0] = ndi.gaussian_filter(h * found, 2) / np.maximum(weight, 1e-3)
        filled[i, 0] = ndi.binary_closing(np.pad(found, 4), iterations=3)[4:-4, 4:-4] & (weight > 0.15)

    points, normals, masks = [], [], []
    for s, m in zip(torch.from_numpy(smooth).to(dev), torch.from_numpy(filled).to(dev)):
        s = F.interpolate(s[None], size=(PATCH, PATCH), mode="bilinear", align_corners=False)[0, 0]
        m = F.interpolate(m[None], size=(PATCH, PATCH), mode="nearest")[0, 0] > 0
        g_row, g_col = torch.gradient(s, dim=0)[0], torch.gradient(s, dim=1)[0]
        pts = mid + grid[:, None, None] * d_row + grid[None, :, None] * d_col + s[..., None] * up
        points.append(pts)
        normals.append(F.normalize(up - g_row[..., None] * d_row - g_col[..., None] * d_col, dim=-1))
        masks.append(m & ((pts >= 0) & (pts <= SIDE - 1)).all(-1))
    return torch.stack(points), torch.stack(normals), torch.stack(masks)


# ---------------------------------------------------------------- ink


def patch_starts(length):
    """Start positions of PATCH-wide windows; one centred window if the sheet is narrower than PATCH."""
    if length <= PATCH:
        return [-(PATCH - length) // 2]
    return sorted({*range(0, length - PATCH, 128), length - PATCH})


@torch.inference_mode()
def read_ink(reader, ct, points, normals, mask, on_gpu=False, readings=1, together=1):
    """Ink probability for every sheet pixel. Only voxels of this cube are read; layers outside it are zero.
    With `on_gpu`, the reader's input is normalised without a trip through the CPU; the values are the same.
    With 4 `readings`, it averages the tile as it is, mirrored each way and mirrored both ways, `together` at a time."""
    from vesuvius.ink_detection.inference.infer import normalize_flat_patch, predict_with_mirror_tta

    mirrors = {1: (), 4: (1, 2)}[readings]  # the rows and columns of a (layer, row, column) tile
    count, height, width = mask.shape
    out = torch.zeros(count, height, width, device=dev)
    weight = torch.zeros_like(out)
    hann = torch.hann_window(PATCH + 2, periodic=False, device=dev)[1:-1]
    window = torch.outer(hann, hann).clamp(min=1e-3)
    for k in range(count):
        stack = torch.stack([sample(ct, points[k] + float(layer) * normals[k]) for layer in LAYERS]).round() * mask[k]
        for a in patch_starts(height):
            for b in patch_starts(width):
                y0, x0, y1, x1 = max(a, 0), max(b, 0), min(a + PATCH, height), min(b + PATCH, width)
                if not mask[k, y0:y1, x0:x1].any():
                    continue
                inner = np.s_[y0 - a : y1 - a, x0 - b : x1 - b]
                patch = torch.zeros(len(LAYERS), PATCH, PATCH, device=dev)
                patch[(slice(None), *inner)] = stack[:, y0:y1, x0:x1]
                x = fast.normalise(patch) if on_gpu and reader.preprocessing == "tifxyz_robust" else None
                if x is None:
                    x = normalize_flat_patch(patch.permute(1, 2, 0).cpu().numpy(), reader.preprocessing)
                    x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).to(dev)
                x = x[None, None]
                with torch.autocast(dev.type, dtype=reader.amp_dtype or torch.float16, enabled=dev.type == "cuda"):
                    prob = predict_with_mirror_tta(reader.model, x, tta_axes=mirrors, tta_batch_size=together)[0, 0]
                out[k, y0:y1, x0:x1] += (prob * window)[inner]
                weight[k, y0:y1, x0:x1] += window[inner]
                breathe()
    return out / weight.clamp(min=1e-9)


def splat(prob, points, normals, mask):
    """Write ink onto the recto slab. Returns summed values and weights, each SIDE^3."""
    value = torch.zeros(SIDE**3, device=dev)
    weight = torch.zeros_like(value)
    p, n, v = points[mask], normals[mask], prob[mask]
    stride = torch.tensor([SIDE * SIDE, SIDE, 1], device=dev)
    for depth in SLAB:
        q = p + float(depth) * n
        low = q.floor()
        frac = q - low
        for corner in np.ndindex(2, 2, 2):
            corner = torch.tensor(corner, device=dev)
            i = (low + corner).long()
            w = torch.where(corner == 1, frac, 1 - frac).prod(-1)
            inside = ((i >= 0) & (i < SIDE)).all(-1)
            j = (i[inside] * stride).sum(-1)
            value.index_add_(0, j, w[inside] * v[inside])
            weight.index_add_(0, j, w[inside])
    return value.view(SIDE, SIDE, SIDE), weight.view(SIDE, SIDE, SIDE)


def process_cube(surface_model, reader, raw, origin, centre, mode=None, readings=1):
    """One cube -> {sheets, mask_bits, values}: ink probability on recto voxels, packed.

    `centre` is the scroll centre (y, x), or one centre per slice of the cube. `mode` is an entry of fast.MODES whose
    fast.tune() was applied to the surface model, or None for the original path. `readings` is as in read_ink.
    """
    ct = torch.from_numpy(raw.astype(np.float32)).to(dev)
    axis = torch.arange(SIDE, device=dev).float()
    offset = np.broadcast_to(np.asarray(centre, np.float64), (SIDE, 2)) - np.array(origin[1:], np.float64)
    offset = torch.from_numpy(offset.astype(np.float32)).to(dev)
    to_centre = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    to_centre[1] = offset[:, 0, None, None] - axis[None, :, None]
    to_centre[2] = offset[:, 1, None, None] - axis[None, None, :]
    if mode is None:
        surface = predict_surface(surface_model, ct, to_centre)
    else:
        surface = fast.predict_surface(surface_model, ct, to_centre, mode)
    sheets = split_sheets(*surface) if mode is None else split_sheets_fast(*surface)
    if sheets is None:
        return dict(sheets=np.array(0))
    together = readings if mode and mode.fused else 1  # rounds differently, by up to 0.0005
    ink = read_ink(reader, ct, *sheets, on_gpu=mode is not None, readings=readings, together=together)
    if mode is None:
        return dict(sheets=np.array(len(sheets[0])), **pack(*splat(ink, *sheets)))
    with fast.deterministic():
        return dict(sheets=np.array(len(sheets[0])), **pack(*splat(ink, *sheets)))


def load_lift(reader):
    """Yupeng Tang's method around the ink reader; see ink3d_lift.py."""
    return ink3d_lift.Lift(reader.model, dev, amp=dev.type == "cuda", **ink3d_lift.OPTS)


def lift_cube(lift, raw, origin, centre):
    """One cube -> {sheets, mask_bits, values} like process_cube, with load_lift()'s method.

    It puts ink on all papyrus within 96 voxels of the cube's centre across the sheets, and 128 along them. It finds no
    separate sheets, so `sheets` is 1, or 0 for a cube with hardly any papyrus.
    """
    if np.count_nonzero(raw) < ink3d_lift.MIN_FILL * raw.size:
        return dict(sheets=np.array(0))
    centre = np.broadcast_to(np.asarray(centre, np.float64), (SIDE, 2))[SIDE // 2]
    outward = np.array([0, *(np.array(origin[1:]) + SIDE / 2 - centre)])
    distance = np.linalg.norm(outward)
    outward = outward / distance if distance > 1 else np.array([0.0, 0.0, 1.0])
    ink = lift.one(raw, outward)
    if not (torch.isfinite(ink).all() and torch.isfinite(lift.valid).all()):
        raise SystemExit(f"cube {tuple(origin)}: the result holds invalid numbers")  # they would spoil its neighbours
    packed = pack(ink, lift.valid * (torch.from_numpy(raw).to(dev) > 0))
    return dict(sheets=np.array(1), mask_bits=packed["mask_bits"], values=packed["values"].astype(np.float16))


# ---------------------------------------------------------------- files


def pack(value, weight):
    """Keep only voxels that received ink values: a bit mask plus their averaged values."""
    m = weight > 0.05
    return dict(mask_bits=np.packbits(m.cpu().numpy()), values=(value[m] / weight[m]).cpu().numpy())


def load_cube(path):
    """(mask, ink) from a checkpoint, or None if the cube held no sheet."""
    with np.load(path) as z:
        if "values" not in z.files:
            return None
        mask = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE)
        ink = np.zeros((SIDE, SIDE, SIDE), np.float32)
        ink[mask] = z["values"]
    return mask, ink


def cube_path(folder, origin):
    """Checkpoint file of the cube whose lowest corner is `origin` (z, y, x)."""
    return Path(folder) / "cube_{}_{}_{}.npz".format(*origin)


def save_atomic(path, arrays):
    """Write a checkpoint so that a crash leaves either the whole file or none."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(path, data):
    """Write a small JSON file so that a crash leaves either the whole file or none."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_complete(path):
    """True if the checkpoint exists and every array in it can be read."""
    try:
        with np.load(path) as z:
            return "sheets" in z.files and all(z[k] is not None for k in z.files)
    except Exception:  # missing, truncated or corrupt: compute it again
        return False


def blend_weight(side):
    """Weight of each voxel when cubes are blended: it falls off over 64 voxels towards the faces."""
    ramp = (np.minimum(np.arange(side) + 1, side - np.arange(side)).clip(max=64) / 64.0).astype(np.float32)
    return ramp[:, None, None] * ramp[None, :, None] * ramp[None, None]


def set_side(side):
    """Set the cube edge in voxels, here and in fast.py."""
    global SIDE, BLEND
    SIDE = fast.SIDE = side
    BLEND = blend_weight(side)


BLEND = blend_weight(SIDE)  # not set_side(): Numba imports this file again by name, which must not reset fast.SIDE


def largest_side(voxel_um):
    """Edge of the largest cube within the 2.5 mm of the 3D Ink prize, in steps of 8 voxels."""
    if not 8 <= voxel_um <= 10:
        raise SystemExit(f"--cube-size largest is for scans of 8 to 10 um per voxel, not {voxel_um}")
    return int(2500 / voxel_um) // 8 * 8


def zarr_codec():
    """Compression of the output chunks."""
    from numcodecs import Blosc

    return Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)


def start_zarr(folder, shape, voxel_um):
    """Write the metadata of the output OME-Zarr (v2, uint8). 0 = no sheet here, 1..255 = ink 0..1."""
    root, level = Path(folder), Path(folder) / "0"
    level.mkdir(parents=True, exist_ok=True)
    group = {
        "multiscales": [
            {
                "version": "0.4",
                "name": "ink",
                "axes": [{"name": axis, "type": "space", "unit": "micrometer"} for axis in "zyx"],
                "datasets": [
                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [voxel_um] * 3}]}
                ],
            }
        ],
        "encoding": "0 = no sheet, 1..255 = ink probability 0..1",
    }
    array = {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": [128, 128, 128],
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": zarr_codec().get_config(),
    }
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (root / ".zattrs").write_text(json.dumps(group))
    (level / ".zarray").write_text(json.dumps(array))


def chunk_users(origins):
    """{output chunk: cubes that overlap it, in the order given}."""
    users = {}
    for origin in origins:
        low, high = np.array(origin) // 128, -(-(np.array(origin) + SIDE) // 128)
        for c in np.ndindex(*(high - low)):
            users.setdefault(tuple(int(v) for v in low + c), []).append(origin)
    return users


def write_chunks(folder, cube_folder, users):
    """Blend the cubes of each chunk in `users` and write the chunks that hold a sheet."""
    codec, level, cache = zarr_codec(), Path(folder) / "0", {}
    for chunk, near in sorted(users.items()):
        total, weight = np.zeros((128,) * 3, np.float32), np.zeros((128,) * 3, np.float32)
        cache = {o: v for o, v in cache.items() if o[0] + SIDE > chunk[0] * 128}  # chunks come in z order
        if len(cache) > 24:
            cache = {o: v for o, v in cache.items() if o in near}
        for origin in near:
            if origin not in cache:
                cache[origin] = load_cube(cube_path(cube_folder, origin))
            if cache[origin] is None:
                continue
            mask, cube_ink = cache[origin]
            start = np.array(chunk) * 128 - np.array(origin)
            src = tuple(slice(max(s, 0), min(s + 128, SIDE)) for s in start)
            dst = tuple(slice(a.start - s, a.stop - s) for a, s in zip(src, start))
            w = BLEND[src] * mask[src]
            total[dst] += cube_ink[src] * w
            weight[dst] += w
        ink = np.clip(total / np.maximum(weight, 1e-9), 0, 1)
        out = np.where(weight > 0, 1 + np.rint(254 * ink), 0).astype(np.uint8)
        if out.any():
            path = level.joinpath(*map(str, chunk))
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(codec.encode(out.tobytes()))
            os.replace(tmp, path)


def write_zarr(folder, cube_folder, origins, shape, voxel_um):
    """Blend the cubes into an OME-Zarr (v2, uint8) in scan coordinates."""
    start_zarr(folder, shape, voxel_um)
    write_chunks(folder, cube_folder, chunk_users(origins))


# ---------------------------------------------------------------- disk work beside the GPU


class OneAtATime:
    """Runs jobs in order: on a thread of its own if `background`, or at once. At most one job is under way.

    An error in a job is raised by the next call, by wait(), or at the end of the `with` block.
    """

    def __init__(self, background):
        self.pool = ThreadPoolExecutor(1) if background else None
        self.last = None

    def __call__(self, job, *args):
        self.wait()
        if self.pool:
            self.last = self.pool.submit(job, *args)
        else:
            job(*args)

    def wait(self):
        last, self.last = self.last, None
        if last:
            last.result()

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        if self.pool:
            self.pool.shutdown()  # finishes the job under way, so that a crash loses no more than it must
        if error is None:
            self.wait()
        elif self.last and self.last.exception():
            print(f"A background job had failed before that: {self.last.exception()!r}", file=sys.stderr, flush=True)


class ReadAhead:
    """Reads cubes in the order of `origins`. While one is in use, a thread already reads the next."""

    def __init__(self, read, origins):
        self.read, self.following = read, dict(zip(origins, origins[1:]))
        self.pool, self.waiting = ThreadPoolExecutor(1), {}

    def __call__(self, origin):
        ahead = self.waiting.pop(origin, None)
        raw = ahead.result() if ahead else self.read(origin)
        following = self.following.get(origin)
        self.waiting = {following: self.pool.submit(self.read, following)} if following else {}
        return raw


# ---------------------------------------------------------------- a whole z-range


def grid_starts(low, high):
    """Cube corners along one axis: every 128 voxels, with a last cube that ends exactly at `high`."""
    if high - low < SIDE:
        raise SystemExit(f"[{low}, {high}) is shorter than one {SIDE}-voxel cube")
    return sorted({*range(low, high - SIDE + 1, 128), high - SIDE})


def grid(shape, z_range, box=None):
    """Corners of the cubes that cover a z-range, in z, y, x order. `box` is (y0, y1, x0, x1); default: all of it."""
    y0, y1, x0, x1 = box or (0, shape[1], 0, shape[2])
    for (low, high), size, axis in zip((z_range, (y0, y1), (x0, x1)), shape, "zyx"):
        if low < 0 or high > size:
            raise SystemExit(f"{axis} range [{low}, {high}) leaves the volume (0 to {size})")
    axes = [grid_starts(low, high) for low, high in (z_range, (y0, y1), (x0, x1))]
    return [(z, y, x) for z in axes[0] for y in axes[1] for x in axes[2]]


def flush_disk(folder):
    """Wait until everything written so far is on the disk that holds `folder`, where the system can do that.

    os.sync() would wait for every disk of the computer, also for a network drive that does not answer.
    """
    if sys.platform != "linux":
        getattr(os, "sync", lambda: None)()
        return
    handle = os.open(folder, os.O_RDONLY)
    try:
        if ctypes.CDLL(None, use_errno=True).syncfs(handle):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(folder))
    finally:
        os.close(handle)


def run_grid(out, origins, shape, voxel_um, compute, keep_cubes=False, background=False):
    """Compute the cubes one z-layer at a time and blend every chunk as soon as no later cube touches it.

    Cube files are deleted once all their chunks are written, so the disk holds two or three layers of them, or one more
    with `background`. A rerun continues where the last one stopped: progress.json is written after the chunks and
    before the deletions, and each step reaches the disk before the next one starts. With `background`, cubes are saved
    and layers are blended while the next cubes are computed, in the same order and with the same bytes.
    """
    cubes, zarr, state = out / "cubes", out / "ink.zarr", out / "progress.json"
    done = json.loads(state.read_text())["layers_done"] if state.is_file() else 0
    if done and not (zarr / "0/.zarray").is_file():
        print(f"{zarr} is gone, so all {done} finished layers are made again", flush=True)
        state.unlink()
        done = 0
    start_zarr(zarr, shape, voxel_um)
    layers = sorted({o[0] for o in origins})
    by_layer = {z: [o for o in origins if o[0] == z] for z in layers}
    users = chunk_users(origins)
    last_layer = {chunk: max(o[0] for o in near) for chunk, near in users.items()}
    last_chunk = {}  # cube -> layer after which no unwritten chunk needs it
    for chunk, near in users.items():
        for origin in near:
            last_chunk[origin] = max(last_chunk.get(origin, 0), last_layer[chunk])
    change, index = [0] * (len(layers) + 1), {z: i for i, z in enumerate(layers)}
    for origin, last in last_chunk.items():
        change[index[origin[0]]] += 1
        change[min(index[last] + 1 + background, len(layers))] -= 1  # in the background, one layer longer
    most = len(origins) if keep_cubes else max(itertools.accumulate(change))
    print(
        f"{len(origins)} cubes in {len(layers)} layers. At most {most} cube files at a time: up to {most * 0.025 * (SIDE / 256) ** 3:.1f} "
        f"GB, {shutil.disk_usage(out).free / 1e9:.0f} GB free",
        flush=True,
    )

    def finish(i, z):
        """Blend the chunks that no later layer touches, note the layer as done, and delete what nothing needs."""
        if i >= done:
            write_chunks(zarr, cubes, {c: near for c, near in users.items() if last_layer[c] == z})
            for folder in (cubes, zarr):  # either may be a link to another disk
                flush_disk(folder)
            tmp = state.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(layers_done=i + 1, layers=len(layers), z=z)))
            os.replace(tmp, state)
            flush_disk(out)
            print(f"layer {i + 1}/{len(layers)} (z {z}) written", flush=True)
        if not keep_cubes:
            for origin in (o for o, last in last_chunk.items() if last == z):
                cube_path(cubes, origin).unlink(missing_ok=True)

    with OneAtATime(background) as save, OneAtATime(background) as blend:
        for i, z in enumerate(layers):
            for origin in by_layer[z] if i >= done else ():
                if not is_complete(cube_path(cubes, origin)):
                    save(save_atomic, cube_path(cubes, origin), compute(origin))
            save.wait()
            blend(finish, i, z)


# ---------------------------------------------------------------- command line


def gpu_status():
    """[temperature C, power W, memory MiB], or None if nvidia-smi is not available."""
    query = ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=30, check=True).stdout
        return [float(v) for v in out.splitlines()[0].split(",")]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def wait_until_cool(limit=86):
    """Pause while the GPU is at or above `limit` C. Returns the last status."""
    status = gpu_status()
    while status and status[0] >= limit:
        time.sleep(10)
        status = gpu_status()
    return status


def pyramid_step(shape, full):
    """Size of a voxel in level-0 voxels if `shape` is a level of a scan whose level 0 has the shape `full`, or None."""
    for step in (1, 2, 4, 8, 16, 32, 64):
        if all(abs(whole / step - size) <= 1 for whole, size in zip(full, shape)):
            return step
    return None


def refuse_reserved(volume, shape, origins, scale=1):
    """The 3D Ink Detection Prize reserves the top third of 13 scans. Do not read them while developing.

    A scan is recognised by its id in `volume`, or by the `shape` being read, which may be any level of its pyramid.
    `scale` is the size of a voxel in level-0 voxels, for a scan known by its id whose shape matches no level.
    """
    for entry in json.loads((HERE / "reserved_bounds.json").read_text())["volumes"]:
        step = pyramid_step(shape, entry["shape_zyx"])
        if step is None and entry["volume"] not in str(volume):
            continue
        top, limit = (max(o[0] for o in origins) + SIDE) * (step or scale), entry["z_reserved_start"]
        if top > limit:
            raise SystemExit(
                f"{entry['scroll']}: z up to {top} enters the reserved region (z >= {limit}). "
                "Use --allow-reserved only for a final submission run."
            )


def empty_octants(raw):
    """How many of a cube's 8 octants are all zero."""
    half = len(raw) // 2
    return 8 - int(raw.reshape(2, half, 2, half, 2, half).any((1, 3, 5)).sum())


def read_cube(volume, origin, warn=True):
    """Raw uint8 CT of one cube. Warns if an octant is empty: masked papyrus, or chunks missing on disk."""
    raw = np.asarray(volume[tuple(slice(a, a + SIDE) for a in origin)])
    empty = empty_octants(raw) if warn else 0
    if empty:
        print(f"warning: cube {origin}: {empty} of 8 octants are all zero (masked, or missing chunks)", flush=True)
    return raw


def read_umbilicus(path, origins, scale=1, one_cube=False):
    """{z: scroll centre} for the cubes' z positions, from a JSON file.

    {"centre_yx": [y, x]} is one centre in voxels of the level being read, as this tool writes it.
    {"control_points": [{"z":, "y":, "x":}, ...]} is villa's format, in level-0 voxels, where `scale` of them make one
    voxel of the level being read. It is interpolated for every slice of a cube. A cube beyond the first or last point
    is refused, not extrapolated. With `one_cube`, a centre that this tool estimated from several cubes is refused.
    """
    data = json.loads(Path(path).read_text())
    if one_cube and ("origins" in data or "method" in data):
        raise SystemExit(
            f"{path} was estimated from several cubes. With --z-range every cube is read on its own, as the 3D Ink "
            "prize asks, so give a scroll centre found in another way."
        )
    layers = sorted({o[0] for o in origins})
    if "centre_yx" in data:
        return {z: data["centre_yx"] for z in layers}
    if not data.get("control_points"):
        raise SystemExit(f'{path} has neither "centre_yx" nor "control_points": see the README for the two formats')
    points = np.array(sorted((p["z"], p["y"], p["x"]) for p in data["control_points"]), np.float64) / scale
    if layers[0] < points[0, 0] or layers[-1] + SIDE - 1 > points[-1, 0]:
        raise SystemExit(f"{path} covers z {points[0, 0]:.0f} to {points[-1, 0]:.0f}, not all of the cubes")
    slices = {z: np.arange(z, z + SIDE) for z in layers}
    return {z: np.stack([np.interp(at, points[:, 0], points[:, i]) for i in (1, 2)], 1) for z, at in slices.items()}


def find_centre(args, surface_model, volume, origins):
    """Scroll centre (y, x) from an earlier run in the same folder, or estimated from the cubes."""
    path, corners = args.out / "umbilicus.json", [list(o) for o in origins]
    if path.is_file():
        centre = json.loads(path.read_text())
        if centre.get("origins") != corners:
            raise SystemExit(f"{path} was estimated from other cubes. Use a new --out folder or pass --umbilicus.")
        return centre["centre_yx"]
    centre = estimate_centre(surface_model, lambda origin: read_cube(volume, origin), origins)
    save_json(path, {**centre, "origins": corners})
    if centre["conditioning"] > 10 or None in centre["split_half_centres"]:
        print("warning: these cubes do not pin down the scroll centre well; consider --umbilicus", flush=True)
    return centre["centre_yx"]


def sha256(path):
    """Checksum of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_settings(out, settings):
    """Refuse to mix cubes made with different settings in one output folder."""
    path = out / "settings.json"
    settings = json.loads(json.dumps(settings))
    if path.is_file():
        before = {"method": "sheets", "cube": 256, "compile": False}  # older folders do not name these
        before |= json.loads(path.read_text())
        changed = [f"{k} ({before.get(k)} -> {v})" for k, v in settings.items() if before.get(k) != v]
        if changed:
            raise SystemExit(f"{out} holds a run with other settings: {'; '.join(changed)}. Use a new --out folder.")
        return
    if (out / "progress.json").is_file() or any((out / "cubes").glob("cube_*.npz")):
        raise SystemExit(f"{out} holds a run but no settings.json. Use a new --out folder.")
    save_json(path, settings)


def parse_args():
    """Command line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volume", required=True, help="OME-Zarr scan: local folder or URL")
    p.add_argument("--volume-id", default="", help="scan id, if the path does not show it")
    p.add_argument("--level", default="0", help="resolution level to read; use the one nearest 8-9.4 um")
    p.add_argument("--voxel-um", type=float, help="voxel size, for the metadata and --cube-size (default: 8.64)")
    p.add_argument(
        "--origin",
        type=int,
        nargs=3,
        action="append",
        metavar=("Z", "Y", "X"),
        help="cube corner; repeat for more cubes",
    )
    p.add_argument("--origins", type=Path, help="JSON list of [z, y, x] corners")
    p.add_argument("--z-range", type=int, nargs=2, metavar=("LOW", "HIGH"), help="cover this z-range with cubes")
    p.add_argument("--box", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"), help="with --z-range: only this part")
    p.add_argument("--keep-cubes", action="store_true", help="with --z-range: keep every cube file (about 25 MB each)")
    p.add_argument(
        "--method",
        choices=("sheets", "lift"),
        default="sheets",
        help="sheets (default): find sheets with a surface model, then read them. lift: Yupeng Tang's method, without a "
        "surface model; it needs --umbilicus and takes none of the four options below",
    )
    p.add_argument(
        "--speed",
        choices=("original", *fast.MODES),
        help="exact (default): same output as original. fast, fastest: faster still, output differs; see README",
    )
    p.add_argument(
        "--readings",
        type=int,
        choices=(1, 4),
        default=1,
        help="4: average four mirrored readings of every tile. Slower; see README (default: 1)",
    )
    p.add_argument(
        "--cube-size",
        choices=("256", "largest"),
        default="256",
        help="largest: the largest cube within 2.5 mm, 288 voxels at 8.64 um. Needs --speed fastest and --voxel-um",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="compile the models: a slower first cube, then faster. Output differs a little. Needs --speed fastest",
    )
    p.add_argument("--out", type=Path, required=True, help="output folder; finished cubes found there are skipped")
    p.add_argument(
        "--umbilicus",
        type=Path,
        help='JSON {"centre_yx": [y, x]} in voxels of --level, or villa\'s {"control_points": [{"z", "y", "x"}, ...]} '
        "in level-0 voxels; needed with --z-range, otherwise estimated from the cubes",
    )
    p.add_argument("--reader", type=Path, default=HERE / "weights/reader-v3.pth")
    p.add_argument("--surface", type=Path, default=HERE / "weights/atlas-mini-h.safetensors")
    p.add_argument("--backbone", type=Path, default=HERE / "weights/dinovol_teacher_backbone.pt")
    p.add_argument("--villa", type=Path, default=os.environ.get("VILLA_DIR"), help="villa checkout (for dinovol/)")
    p.add_argument("--vram-fraction", type=float, default=0.75, help="largest share of GPU memory to use")
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="where to run; auto uses CUDA if available, otherwise the CPU (default: auto)",
    )
    p.add_argument("--allow-reserved", action="store_true", help="permit the regions reserved by the 3D Ink prize")
    args = p.parse_args()
    if args.z_range and (args.origin or args.origins):
        p.error("give cubes or a --z-range, not both")
    if args.z_range and not args.umbilicus:
        p.error("--z-range needs --umbilicus: each cube is read on its own, so no centre is estimated across cubes")
    if (args.box or args.keep_cubes) and not args.z_range:
        p.error("--box and --keep-cubes go with --z-range")
    if args.method == "lift":
        given = dict(speed=args.speed, readings=args.readings > 1, compile=args.compile)
        given["cube-size"] = args.cube_size != "256"
        if any(given.values()):
            raise SystemExit("--method lift does not go with " + ", ".join(f"--{k}" for k, v in given.items() if v))
        if not args.umbilicus:
            raise SystemExit("--method lift needs --umbilicus: it cannot estimate the scroll centre")
        if SIDE * (args.voxel_um or 0) > 2500:
            raise SystemExit(f"--method lift reads {SIDE} voxels a side, more than 2.5 mm at {args.voxel_um} um per voxel")
    else:
        args.speed = args.speed or "exact"
    if args.cube_size == "largest" and args.voxel_um is None:
        raise SystemExit("--cube-size largest needs the scan's voxel size: give --voxel-um")
    if args.cube_size == "largest" and args.speed != "fastest":
        raise SystemExit("--cube-size largest goes with --speed fastest")
    if args.compile and args.speed != "fastest":
        raise SystemExit("--compile goes with --speed fastest")
    args.voxel_um = args.voxel_um or 8.64
    args.weights = {k: getattr(args, k) for k in ("reader", "surface", "backbone")[: 1 if args.method == "lift" else 3]}
    missing = [str(f) for f in args.weights.values() if not f.is_file()]
    if missing:
        p.error("weights not found: " + ", ".join(missing) + ". Run fetch_weights.py first.")
    return args


def main():
    """Run every requested cube and blend them into one OME-Zarr."""
    global dev, _pause
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but no CUDA GPU is available. Use --device cpu.")
    dev = torch.device(device)
    mode = fast.MODES.get(args.speed)
    if mode:
        _pause = 0
        if mode.fused and dev.type != "cuda":
            raise SystemExit(f"--speed {args.speed} needs a CUDA GPU. Use --speed exact.")
        problem = mode.fused and fast.fused_kernels_missing()
        if problem:
            print(f"warning: villa's fused kernels cannot run: {problem}. Slower, and rounded differently", flush=True)
    if args.cube_size == "largest":
        set_side(largest_side(args.voxel_um))
        mode = fast.sized(mode, SIDE)
        print(f"cubes of {SIDE} voxels, {SIDE * args.voxel_um / 1000:.2f} mm", flush=True)
    if args.villa:
        sys.path.insert(0, str(args.villa / "dinovol"))
    from vesuvius.ink_detection.volume_io import open_volume

    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    volume = open_volume(args.volume, args.level)
    shape = tuple(int(v) for v in volume.shape)
    full = shape if args.level == "0" else tuple(int(v) for v in open_volume(args.volume, "0").shape)
    scale = round(full[0] / shape[0])  # level-0 voxels per voxel of the level being read
    if args.z_range:
        origins = grid(shape, args.z_range, args.box)
        if args.method == "lift":
            print("The outer part of the range is only partly covered: ask for 128 voxels more on each side", flush=True)
    else:
        origins = [tuple(o) for o in (args.origin or [])]
        if args.origins:
            origins += [tuple(int(v) for v in o) for o in json.loads(args.origins.read_text())]
    if not origins:
        raise SystemExit("Give at least one --origin, an --origins file or a --z-range.")
    if not args.allow_reserved:
        refuse_reserved(f"{args.volume} {args.volume_id}", shape, origins, scale)
    for origin in origins:
        if min(origin) < 0 or any(a + SIDE > size for a, size in zip(origin, shape)):
            raise SystemExit(f"cube {origin} leaves the volume {shape}")

    cubes = args.out / "cubes"
    cubes.mkdir(parents=True, exist_ok=True)
    if args.umbilicus:
        centres = read_umbilicus(args.umbilicus, origins, scale, one_cube=bool(args.z_range))
        if any((np.asarray(c) < 0).any() or (np.asarray(c) >= shape[1:]).any() for c in centres.values()):
            print(f"warning: the scroll centre in {args.umbilicus} lies outside the scan. Check its units", flush=True)
    lift = args.method == "lift"
    surface_model = None if lift else load_surface_model(args.surface, args.backbone)
    reader = load_lift(load_reader(args.reader)) if lift else load_reader(args.reader)
    if not args.umbilicus:
        centre = find_centre(args, surface_model, volume, origins)
        print("scroll centre (y, x):", [round(v, 1) for v in centre], flush=True)
        centres = {o[0]: centre for o in origins}
    used = json.loads((args.umbilicus or args.out / "umbilicus.json").read_text())
    check_settings(
        args.out,
        dict(
            volume=args.volume,
            level=args.level,
            method=args.method,
            speed=args.speed,
            readings=args.readings,
            device=dev.type,
            z_range=args.z_range,
            box=args.box,
            cube=SIDE,
            compile=args.compile,
            centre=used.get("centre_yx") or used["control_points"],
            weights={k: sha256(f) for k, f in args.weights.items()},
        ),
    )
    if mode:
        fast.tune(surface_model, mode)  # after the centre, which every mode estimates in the original way
    if args.compile:
        fast.compile_models(surface_model, reader)

    start, checked = time.time(), 0.0
    count = dict(computed=0, empty=0, partly_empty=0)

    def read(origin):
        return read_cube(volume, origin, warn=not args.z_range)

    todo = list(dict.fromkeys(origins))  # a repeat would be computed again while its file is still being written
    quick = bool(mode) or lift  # without the pauses of the original
    if quick:
        read = ReadAhead(read, todo)

    def compute(origin):
        """One cube, or an empty result if the crop holds no papyrus."""
        nonlocal checked
        raw = read(origin)
        empty = empty_octants(raw)
        if quick and empty == 8:
            count["empty"] += 1
            return dict(sheets=np.array(0))
        count["partly_empty"] += empty > 0
        if not quick or time.time() - checked > 20:  # nvidia-smi is slow under WSL
            status, checked = wait_until_cool(), time.time()
            if status and count["computed"] % 10 == 0:
                temperature, power, memory = status
                with open(args.out / "progress.log", "a") as log:
                    log.write(
                        f"cube {count['computed'] + 1} of at most {len(origins)}, {temperature:.0f} C, {power:.0f} W, "
                        f"{memory:.0f} MiB, {time.time() - start:.0f} s\n"
                    )
        if lift:
            result = lift_cube(reader, raw, origin, centres[origin[0]])
        else:
            result = process_cube(surface_model, reader, raw, origin, centres[origin[0]], mode, args.readings)
        count["computed"] += 1
        if not quick:
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            time.sleep(0.25)
        return result

    if args.z_range:
        run_grid(args.out, origins, shape, args.voxel_um, compute, args.keep_cubes, background=quick)
    else:
        with OneAtATime(quick) as save:
            for origin in todo:
                path = cube_path(cubes, origin)
                if not is_complete(path):
                    save(save_atomic, path, compute(origin))
    seconds = time.time() - start
    tally = f"{count['computed']} computed, {count['empty']} empty"
    print(f"{len(origins)} cubes done in {seconds:.0f} s ({tally})", flush=True)
    if count["partly_empty"]:
        print(f"{count['partly_empty']} cubes were partly all zero: masked, or missing on disk", flush=True)
    if not args.z_range:
        write_zarr(args.out / "ink.zarr", cubes, origins, shape, args.voxel_um)
    print("wrote", args.out / "ink.zarr")


if __name__ == "__main__":
    main()
