"""Checks that need no GPU, weights or scan. Run them through villa's environment:

uv run --project "$VILLA_DIR/vesuvius" --extra models python tests/test_fast.py
"""
import functools
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import incrop_3d_ink as tool  # noqa: E402  (sets thread limits first)

import fast  # noqa: E402
import torch  # noqa: E402
import vesuvius  # noqa: E402

sys.path.insert(0, str(Path(list(vesuvius.__path__)[0]).parents[2] / "dinovol"))  # what --villa does

SHAPE = (640, 384, 256)


@functools.lru_cache(maxsize=None)
def fake_cube(origin):
    """A made-up cube with a slanted sheet, different for each origin. Some cubes are empty."""
    rng = np.random.default_rng(list(origin))
    if sum(origin) // 128 % 5 == 2:
        return dict(sheets=np.array(0))
    mask = np.zeros((tool.SIDE,) * 3, bool)
    mask[:, 60 + sum(origin) % 90 :: 97, 10:200] = True
    return dict(sheets=np.array(1), mask_bits=np.packbits(mask), values=rng.random(int(mask.sum()), np.float32))


def files(folder):
    """{relative path: content} of a Zarr. Chunks are decoded: Blosc's threads store blocks in any order."""
    decode = tool.zarr_codec().decode
    paths = [p for p in sorted(Path(folder).rglob("*")) if p.is_file()]
    return {str(p.relative_to(folder)): p.read_bytes() if p.name[0] == "." else decode(p.read_bytes()) for p in paths}


class FakeSurfaceModel(torch.nn.Module):
    """Stands in for atlas-mini-h: standardises each window as it does, then returns made-up bands and normals."""

    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Linear(1, 1)  # the original asks this for its device

    def forward(self, ct):
        x = ct.float()[:, None]
        x = (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True)
        return x * 0.7, torch.cat((x, x.roll(1, 3) - 0.2, 0.3 - x), 1)


class Surface(unittest.TestCase):
    def test_exact_mode_is_the_original_loop(self):
        rng = np.random.default_rng(2)
        ct = torch.from_numpy(rng.integers(0, 256, (tool.SIDE,) * 3).astype(np.float32))
        to_centre = torch.zeros(3, *ct.shape)
        to_centre[1:] = torch.from_numpy(rng.normal(0, 900, (2, *ct.shape)).astype(np.float32))
        tool.dev = torch.device("cpu")
        model = FakeSurfaceModel()
        with torch.inference_mode():
            expected = tool.predict_surface(model, ct, to_centre)
        for got, want in zip(fast.predict_surface(model, ct, to_centre, fast.MODES["exact"]), expected):
            self.assertTrue(torch.equal(got, want), f"largest difference {(got - want).abs().max():.2e}")


class Normalise(unittest.TestCase):
    def test_same_bytes_as_villa(self):
        from vesuvius.ink_detection.inference.infer import normalize_flat_patch

        rng = np.random.default_rng(1)
        patches = {
            "papyrus": rng.normal(110, 30, (17, 96, 96)),
            "a third padding": rng.normal(110, 30, (17, 96, 96)) * (rng.random((1, 96, 96)) > 0.33),
            "mostly padding": rng.normal(110, 30, (17, 96, 96)) * (rng.random((1, 96, 96)) > 0.8),
            "dark and bright only": rng.choice([0, 255], (17, 96, 96)),
            "one value": np.full((17, 96, 96), 7),
            "all zero": np.zeros((17, 96, 96)),
            "few voxels": rng.normal(90, 60, (17, 3, 2)),
        }
        for name, patch in patches.items():
            patch = np.clip(patch, 0, 255).astype(np.uint8).astype(np.float32)  # as sampled from a uint8 scan
            expected = normalize_flat_patch(patch.transpose(1, 2, 0).copy(), "tifxyz_robust").transpose(2, 0, 1)
            got = fast.normalise(torch.from_numpy(patch)).numpy()
            with self.subTest(name):
                self.assertEqual(got.dtype, expected.dtype)
                self.assertEqual(got.tobytes(), np.ascontiguousarray(expected).tobytes())

    def test_leaves_other_values_to_villa(self):
        for value in (0.5, -1.0, 256.0, -0.0, float("nan")):
            patch = torch.full((17, 8, 8), 3.0)
            patch[4, 2, 1] = value
            self.assertIsNone(fast.normalise(patch), value)


class Grid(unittest.TestCase):
    def test_covers_the_range_and_nothing_else(self):
        shape = (640, 512, 512)
        for z_range, box in (((0, 640), None), ((100, 487), (3, 400, 10, 300)), ((128, 384), (0, 256, 0, 256))):
            origins = tool.grid(shape, z_range, box)
            seen = np.zeros(shape, bool)
            for origin in origins:
                seen[tuple(slice(a, a + tool.SIDE) for a in origin)] = True
            y0, y1, x0, x1 = box or (0, 512, 0, 512)
            want = np.zeros(shape, bool)
            want[z_range[0] : z_range[1], y0:y1, x0:x1] = True
            self.assertTrue((seen == want).all(), (z_range, box))
            self.assertEqual(len(origins), len(set(origins)))

    def test_refuses_bad_ranges(self):
        for z_range, box in (((0, 641), None), ((0, 200), None), ((-1, 300), None), ((0, 256), (0, 385, 0, 256))):
            with self.assertRaises(SystemExit):
                tool.grid(SHAPE, z_range, box)

    def test_reserved_region_is_refused(self):
        entry = json.loads((tool.HERE / "reserved_bounds.json").read_text())["volumes"][0]
        limit = entry["z_reserved_start"]
        tool.refuse_reserved(entry["volume"], [(limit - 256, 0, 0)])
        with self.assertRaises(SystemExit):
            tool.refuse_reserved(entry["volume"], [(limit - 255, 0, 0)])


class RunGrid(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.origins = tool.grid(SHAPE, (0, 600))  # the last layer is not on the 128 grid
        whole = self.root / "whole"
        (whole / "cubes").mkdir(parents=True)
        for origin in self.origins:
            tool.save_atomic(tool.cube_path(whole / "cubes", origin), fake_cube(origin))
        tool.write_zarr(whole / "ink.zarr", whole / "cubes", self.origins, SHAPE, 8.64)
        self.expected = files(whole / "ink.zarr")

    def run_grid(self, name, compute, **options):
        out = self.root / name
        (out / "cubes").mkdir(parents=True, exist_ok=True)
        tool.run_grid(out, self.origins, SHAPE, 8.64, compute, **options)
        return out

    def test_same_bytes_as_blending_at_the_end(self):
        most = 0

        def compute(origin):
            nonlocal most
            most = max(most, len(list((self.root / "a/cubes").glob("*.npz"))))
            return fake_cube(origin)

        out = self.run_grid("a", compute)
        self.assertTrue(files(out / "ink.zarr") == self.expected)
        self.assertEqual(list((out / "cubes").iterdir()), [])
        self.assertLess(most, len(self.origins))  # it did not wait until the end to delete
        kept = self.run_grid("b", fake_cube, keep_cubes=True) / "cubes"
        self.assertEqual(len(list(kept.iterdir())), len(self.origins))

    def test_continues_after_a_crash_anywhere(self):
        for stop in range(len(self.origins)):
            calls = []

            def crash(origin):
                if len(calls) == stop:
                    raise KeyboardInterrupt
                calls.append(origin)
                return fake_cube(origin)

            with self.assertRaises(KeyboardInterrupt):
                self.run_grid(f"stop{stop}", crash)
            again = []
            out = self.run_grid(f"stop{stop}", lambda o: again.append(o) or fake_cube(o))
            with self.subTest(stop=stop):
                self.assertTrue(files(out / "ink.zarr") == self.expected)
                self.assertEqual(calls + again, self.origins)  # nothing computed twice, nothing skipped

    def test_a_finished_run_does_nothing(self):
        self.run_grid("a", fake_cube)
        out = self.run_grid("a", lambda o: self.fail("computed again"))
        self.assertTrue(files(out / "ink.zarr") == self.expected)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def umbilicus(self, data, *layers):
        path = self.root / "umbilicus.json"
        path.write_text(json.dumps(data))
        return tool.read_umbilicus(path, [(z, 0, 0) for z in layers])

    def test_umbilicus(self):
        self.assertEqual(self.umbilicus({"centre_yx": [5.5, 7]}, 0, 128), {0: [5.5, 7], 128: [5.5, 7]})
        points = [dict(z=400, y=80, x=10), dict(z=0, y=0, x=10), dict(z=200, y=40, x=30)]  # any order
        centre = self.umbilicus({"control_points": points}, 0, 100)
        self.assertEqual(centre[0].shape, (256, 2))
        np.testing.assert_allclose(centre[100][[0, 100, 200]], [[20, 20], [40, 30], [60, 20]])
        with self.assertRaises(SystemExit):
            self.umbilicus({"control_points": points}, 0, 256)

    def test_settings_do_not_mix(self):
        cubes = self.root / "cubes"
        cubes.mkdir()
        tool.check_settings(self.root, dict(speed="fast", box=None))
        tool.check_settings(self.root, dict(speed="fast", box=None))
        with self.assertRaises(SystemExit):
            tool.check_settings(self.root, dict(speed="exact", box=None))
        (self.root / "settings.json").unlink()
        tool.save_atomic(tool.cube_path(cubes, (0, 0, 0)), dict(sheets=np.array(0)))
        with self.assertRaises(SystemExit):
            tool.check_settings(self.root, dict(speed="fast", box=None))
        tool.check_settings(self.root, dict(speed="original", box=None))


if __name__ == "__main__":
    unittest.main()
