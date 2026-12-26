#!/usr/bin/env python3
"""Compare runs of the two benchmark strips made with different --speed settings. The first run is the reference.

    python benchmark/compare_modes.py --data data/ --run original=runs/original --run fastest=runs/fastest \
        --out runs/modes.json --figure runs/modes.png

Each run folder holds PHerc1447/ and PHerc0841/ as written by incrop_3d_ink.py. Surface points, labels, blending and AUC are
benchmark.py's. The intervals are not: this script resamples blocks of 256 px, about the size of a letter, where
benchmark.py takes 64 px. Smaller blocks treat parts of one letter as independent, which makes the intervals too narrow.
With --block 64 --rounds 400 both give the same numbers. Differences between runs are paired. Each score is also given
without the cubes that touch the surface model's training data. It uses no GPU.
"""
import argparse
import json
from pathlib import Path

import benchmark  # sets thread limits first
import numpy as np

tool = benchmark.tool


def cube_differences(strip, folder, reference):
    """How much the stored cubes of one run differ from the reference, before any blending or scoring."""
    same_file = same_sheets = both = either = 0
    total = np.zeros(5)  # sums over shared voxels: x, y, xx, yy, xy
    change = np.zeros(1001, np.int64)  # histogram of |difference| in steps of 0.001
    for origin in strip.cubes:
        paths = [tool.cube_path(f, origin) for f in (folder, reference)]
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            same_sheets += int(a["sheets"]) == int(b["sheets"])
        loaded = [tool.load_cube(p) or (np.zeros((tool.SIDE,) * 3, bool), None) for p in paths]
        (mask_a, a), (mask_b, b) = loaded
        shared = mask_a & mask_b
        n = int(shared.sum())
        both, either = both + n, either + int((mask_a | mask_b).sum())
        if n:
            x, y = a[shared].astype(np.float64), b[shared].astype(np.float64)
            total += [x.sum(), y.sum(), x @ x, y @ y, x @ y]
            change += np.bincount((np.abs(x - y) * 1000).astype(int), minlength=1001)
            same_file += (mask_a == mask_b).all() and (x == y).all()
        else:
            same_file += not (mask_a.any() or mask_b.any())
    sx, sy, xx, yy, xy = total
    r = (both * xy - sx * sy) / np.sqrt((both * xx - sx**2) * (both * yy - sy**2))
    share = np.cumsum(change) / change.sum()
    return dict(
        cubes=len(strip.cubes),
        identical_cubes=int(same_file),
        same_sheet_count=int(same_sheets),
        voxels_in_both=round(both / either, 4),
        correlation=round(float(r), 4),
        median_change=float(np.searchsorted(share, 0.5) / 1000),
        change_95th_percentile=float(np.searchsorted(share, 0.95) / 1000),
    )


def score(images, ink, use, reference, side, rounds):
    """AUC of every run and its difference from the reference, with 95% intervals from resampling blocks of `side` px.

    The same bootstrap as benchmark.score, which has blocks of 64 px and sorts the pixels again in every round.
    """
    yy, xx = np.mgrid[0 : use.shape[0], 0 : use.shape[1]]
    use = use & (yy % 2 == 0) & (xx % 2 == 0)
    y, block = ink[use], (yy[use] // side) * 1000 + xx[use] // side
    ids, inverse = np.unique(block, return_inverse=True)
    rng = np.random.default_rng(0)
    level = {name: np.unique(image[use], return_inverse=True)[1] for name, image in images.items()}
    boot = {name: [] for name in images}
    for _ in range(rounds):
        times = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse]  # each pixel is drawn
        for name in images:
            on, off = np.bincount(level[name], times * y), np.bincount(level[name], times * ~y)
            boot[name].append(float((on * (np.cumsum(off) - off / 2)).sum() / (on.sum() * off.sum())))
    full = {name: benchmark.auc(image[use], y) for name, image in images.items()}
    out = {name: dict(auc=round(full[name], 3), ci95=benchmark.interval(boot[name])) for name in images}
    for name in images:
        if name != reference:
            low, high = benchmark.interval(np.array(boot[reference]) - np.array(boot[name]))
            delta = -round(full[reference] - full[name], 3)
            out[name]["auc_minus_reference"] = dict(delta=delta, ci95=[-high, -low])
    return out


def draw(maps, scores, strips, out):
    """One column per strip: the human label, then the ink map of every run with one contrast rule."""
    import figure
    import matplotlib.pyplot as plt

    names = list(next(iter(maps.values()))["runs"])
    fig, axes = plt.subplots(
        len(names) + 1, 2, figsize=(15, 2.25 * (len(names) + 1)), width_ratios=[2499 / 605, 1600 / 522], squeeze=False
    )
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("#33415c")
    for column, (scroll, (x0, x1)) in enumerate(figure.CROPS.items()):
        saved, crop = maps[scroll], slice(x0, x1)
        ink, area, ok = (saved[k][:, crop] for k in ("ink", "area", "ok"))
        figure.draw_label(axes[0, column], ink, area, ok, strips[scroll]["voxel_um"], cmap)
        axes[0, column].set_title(f"{scroll}: human ink label", loc="left", fontsize=11)
        for row, name in enumerate(names, 1):
            figure.draw_map(axes[row, column], saved["runs"][name], crop, ink, area, cmap)
            result = scores[scroll][name]
            title = f"{name}: AUC {result['auc']:.3f} [{result['ci95'][0]:.2f}, {result['ci95'][1]:.2f}]"
            axes[row, column].set_title(title, loc="left", fontsize=11)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(out, dpi=80, pil_kwargs=dict(optimize=True))
    print("wrote", out, out.stat().st_size, "bytes")


def main():
    """Score every run on both strips and print one line per run."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder filled by fetch_data.py")
    p.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER", help="first one is the reference")
    p.add_argument("--strip", action="append", choices=("PHerc1447", "PHerc0841"), help="default: both")
    p.add_argument("--out", type=Path, required=True, help="JSON with all numbers")
    p.add_argument("--block", type=int, default=256, help="side of the resampled blocks in pixels (default: 256)")
    p.add_argument("--rounds", type=int, default=2000, help="bootstrap rounds (default: 2000)")
    p.add_argument("--figure", type=Path, help="PNG with the ink maps side by side (needs both strips)")
    args = p.parse_args()
    runs = {name: Path(folder) for name, folder in (r.split("=", 1) for r in args.run)}
    reference = next(iter(runs))
    strips = json.loads((benchmark.HERE / "strips.json").read_text())
    windows = json.loads((args.data / "docs/atlas_windows.json").read_text())
    scores, maps = {}, {}
    for scroll in args.strip or strips:
        strip = benchmark.Strip(args.data, runs[reference], scroll, strips[scroll])
        images = {}
        for name, folder in runs.items():
            images[name] = np.full(strip.ok.shape, np.nan, np.float32)
            images[name][strip.ok] = strip.read_saved(folder / scroll / "cubes")
        ink, area = strip.full["ink"][strip.cut], strip.full["area"][strip.cut] & strip.ok
        maps[scroll] = dict(ink=ink, area=area, ok=strip.ok, runs=images)
        scores[scroll] = {}
        result = score(images, ink, area, reference, args.block, args.rounds)
        away = area & ~benchmark.near_training(strip, windows)[1]
        outside = score(images, ink, away, reference, args.block, args.rounds)
        for name, folder in runs.items():
            entry = dict(result[name], coverage=round(float((images[name][strip.ok] > 0).mean()), 4))
            entry["outside_surface_training_cubes"] = outside[name]
            if name != reference:
                entry["cubes"] = cube_differences(strip, folder / scroll / "cubes", runs[reference] / scroll / "cubes")
            scores[scroll][name] = entry
            print(scroll, name, json.dumps(entry), flush=True)
    args.out.write_text(json.dumps(dict(reference=reference, strips=scores), indent=1) + "\n")
    print("wrote", args.out)
    if args.figure:
        draw(maps, scores, strips, args.figure)


if __name__ == "__main__":
    main()
