"""Checks that need no GPU, weights or scan. Run them through villa's environment:

uv run --project "$VILLA_DIR/vesuvius" --extra models python tests/test_fast.py
"""
import contextlib
import dataclasses
import functools
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / folder) for folder in (".", "benchmark")]
import incrop_3d_ink as tool  # noqa: E402  (sets thread limits first)

import fast  # noqa: E402
import benchmark  # noqa: E402
import compare_modes  # noqa: E402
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

    def test_no_cuda_warning_on_the_cpu(self):
        ct = torch.rand(tool.SIDE, tool.SIDE, tool.SIDE)
        with warnings.catch_warnings(), mock.patch("torch.cuda.is_available", return_value=False):
            warnings.simplefilter("error")
            fast.predict_surface(FakeSurfaceModel(), ct, torch.ones(3, *ct.shape), fast.MODES["exact"])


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
        whole = entry["shape_zyx"]
        half = [(v + 1) // 2 for v in whole]
        cases = ((entry["volume"], whole, limit), ("a renamed copy", whole, limit), ("scan.zarr/1", half, limit // 2))
        for name, shape, end in cases + ((entry["volume"], (4096, 512, 512), limit),):
            tool.refuse_reserved(name, shape, [(end - 256, 0, 0)])
            with self.assertRaises(SystemExit, msg=(name, shape)):
                tool.refuse_reserved(name, shape, [(end - 254, 0, 0)])
        tool.refuse_reserved("another scan", (30000, 512, 512), [(29000, 0, 0)])
        part = (entry["volume"], (4096, 512, 512))  # known by its id only, read at half size
        tool.refuse_reserved(*part, [(limit // 2 - 256, 0, 0)], 2)
        with self.assertRaises(SystemExit):
            tool.refuse_reserved(*part, [(limit // 2 - 254, 0, 0)], 2)


class RunGrid(unittest.TestCase):
    options = {}
    may_be_lost = 1  # cubes that a crash may cost: the one whose file was being saved

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        flush = mock.patch.object(tool, "flush_disk", lambda folder: None)  # slow on a busy disk, and no test can see it
        flush.start()
        self.addCleanup(flush.stop)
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
        tool.run_grid(out, self.origins, SHAPE, 8.64, compute, **self.options, **options)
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

    def test_continues_after_a_crash_at_any_file_step(self):
        """Fail at the n-th rename or delete, for every n. Work that reached the disk must not be lost."""
        shape = (512, 256, 256)
        origins = tool.grid(shape, (0, 512))
        run = functools.partial(tool.run_grid, origins=origins, shape=shape, voxel_um=8.64, **self.options)
        whole = self.root / "small"
        (whole / "cubes").mkdir(parents=True)
        run(whole, compute=fake_cube)
        expected, step, crashed = files(whole / "ink.zarr"), 0, True
        while crashed:
            out, calls, crashed = self.root / f"step{step}", [], None
            (out / "cubes").mkdir(parents=True)
            real = dict(replace=tool.os.replace, unlink=Path.unlink)
            count = iter(range(10**6))

            def fail_or(action, target, *args, **kwargs):
                nonlocal crashed
                if next(count) == step:
                    crashed = Path(args[0] if args else target).name
                    raise KeyboardInterrupt
                return real[action](target, *args, **kwargs)

            with (
                mock.patch.object(tool.os, "replace", lambda a, b: fail_or("replace", a, b)),
                mock.patch.object(Path, "unlink", lambda p, missing_ok=False: fail_or("unlink", p)),
                contextlib.suppress(KeyboardInterrupt),
            ):
                run(out, compute=lambda o: calls.append(o) or fake_cube(o))
            run(out, compute=lambda o: calls.append(o) or fake_cube(o))
            with self.subTest(step=step, crashed_at=crashed):
                self.assertTrue(files(out / "ink.zarr") == expected)
                lost = len(calls) - len(origins)
                self.assertLessEqual(lost, self.may_be_lost * int(bool(crashed) and crashed.startswith("cube_")))
            step += 1
        self.assertGreater(step, 20)

    def test_starts_over_if_the_output_is_gone(self):
        out = self.run_grid("a", fake_cube)
        tool.shutil.rmtree(out / "ink.zarr")
        self.assertTrue(files(self.run_grid("a", fake_cube) / "ink.zarr") == self.expected)

    def test_a_finished_run_does_nothing(self):
        self.run_grid("a", fake_cube)
        out = self.run_grid("a", lambda o: self.fail("computed again"))
        self.assertTrue(files(out / "ink.zarr") == self.expected)


class SplitSheets(unittest.TestCase):
    """The faster way to split the surface into sheets gives the same bits as the original."""

    def sheets(self, tilt, spacing, side, holes=0.02):
        z, y, x = np.indices((side,) * 3).astype(np.float32)
        n = (np.array(tilt) / np.linalg.norm(tilt)).astype(np.float32)
        height = z * n[0] + y * n[1] + x * n[2] + 3 * np.sin(z / 30) - side / 2 * n.sum()
        band = np.zeros((side,) * 3, np.float32)
        for k, middle in enumerate(np.arange(-0.9 * side, 0.9 * side, spacing)):
            there = np.random.default_rng(k).random(band.shape) >= holes
            band = np.maximum(band, np.exp(-(((height - middle) / 1.5) ** 2)) * there)
        return torch.from_numpy(band).float(), torch.from_numpy(np.broadcast_to(n[:, None, None, None], (3, *band.shape)).copy())

    def test_same_bits(self):
        # a smaller sheet image than the tool's 384 keeps the original quick; one case has sheets that leave the cube
        for patch, side, tilt, spacing in ((96, 64, (0.1, 0.95, 0.3), 17), (64, 96, (0.6, 0.6, -0.5), 11), (96, 72, (0.05, -0.2, 0.97), 7)):
            with self.subTest(tilt=tilt), mock.patch.multiple(tool, PATCH=patch, SIDE=side, MIN_AREA=200, dev=torch.device("cpu")):
                surface = self.sheets(tilt, spacing, side)
                expected, got = tool.split_sheets(*surface), tool.split_sheets_fast(*surface)
                self.assertGreater(len(expected[0]), 2)
                for a, b in zip(expected, got, strict=True):
                    self.assertTrue(torch.equal(a, b))

    def test_same_bits_without_a_direction(self):
        """Normals that cancel out give no direction to look along. The original then returns something, and so must this."""
        with mock.patch.multiple(tool, PATCH=64, SIDE=64, MIN_AREA=40, dev=torch.device("cpu")):
            band = torch.zeros(64, 64, 64)
            band[:, 30:34] = 0.9
            surface = band, torch.zeros(3, 64, 64, 64)
            expected, got = tool.split_sheets(*surface), tool.split_sheets_fast(*surface)
            for a, b in zip(expected, got, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_nothing_to_find(self):
        with mock.patch.multiple(tool, PATCH=64, SIDE=48, dev=torch.device("cpu")):
            empty = torch.zeros(48, 48, 48), torch.ones(3, 48, 48, 48)
            self.assertIsNone(tool.split_sheets_fast(*empty))
            small = self.sheets((0.1, 0.95, 0.3), 17, 48)
            self.assertIsNone(tool.split_sheets(*small))  # every sheet is under MIN_AREA
            self.assertIsNone(tool.split_sheets_fast(*small))


class FlushDisk(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "only Linux can flush one file system")
    def test_does_not_wait_for_other_disks(self):
        """os.sync() waits for every disk of the computer: a network drive that does not answer would stop the run."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tool.os, "sync") as every_disk:
            out = Path(folder)
            (out / "cubes").mkdir()
            tool.run_grid(out, [(0, 0, 0)], (256, 256, 256), 8.64, fake_cube)
            self.assertTrue((out / "progress.json").is_file())
        every_disk.assert_not_called()

    def test_flushes_the_chunks_before_it_notes_the_layer(self):
        """The Zarr and the cubes may be links to other disks, so each folder is flushed by its own name."""
        flushed = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "cubes").mkdir()
            note = lambda path: flushed.append((path.name, (out / "progress.json").is_file(), (out / "ink.zarr/0/0/0/0").is_file()))
            with mock.patch.object(tool, "flush_disk", note):
                tool.run_grid(out, [(0, 0, 0)], (256, 256, 256), 8.64, fake_cube)
        self.assertEqual(flushed, [("cubes", False, True), ("ink.zarr", False, True), (out.name, True, True)])

    @unittest.skipUnless(sys.platform == "linux", "only Linux reports it")
    def test_a_failed_flush_stops_the_run(self):
        with mock.patch.object(tool.ctypes, "CDLL") as libc, self.assertRaises(OSError):
            libc.return_value.syncfs.return_value = -1
            tool.flush_disk(".")


class RunGridInBackground(RunGrid):
    """The same promises when files are saved and layers are blended while the next cubes are computed."""

    options = dict(background=True)
    may_be_lost = 2  # the one being saved, and the one computed meanwhile

    def test_does_not_wait_for_the_disk(self):
        """The second cube is computed while the file of the first is still being written."""
        second, saved_while_waiting = threading.Event(), []
        save = tool.save_atomic

        def slow_save(path, arrays):
            saved_while_waiting.append(second.wait(5))
            save(path, arrays)

        def compute(origin):
            if origin == self.origins[1]:
                second.set()
            return fake_cube(origin)

        with mock.patch.object(tool, "save_atomic", slow_save):
            out = self.run_grid("slow", compute)
        self.assertTrue(all(saved_while_waiting))
        self.assertTrue(files(out / "ink.zarr") == self.expected)

    def test_a_full_disk_stops_the_run(self):
        calls = []
        with mock.patch.object(tool, "save_atomic", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            self.run_grid("full", lambda o: calls.append(o) or fake_cube(o))
        self.assertLessEqual(len(calls), 2)

    def test_an_error_does_not_hide_that_the_disk_is_full(self):
        printed = io.StringIO()
        with contextlib.redirect_stderr(printed), self.assertRaisesRegex(RuntimeError, "out of memory"):
            with tool.OneAtATime(True) as save:
                save(mock.Mock(side_effect=OSError("disk full")))
                raise RuntimeError("out of memory")
        self.assertIn("disk full", printed.getvalue())


class ReadAhead(unittest.TestCase):
    ORIGINS = [(0, 0, k) for k in range(4)]

    def test_reads_the_next_cube_while_this_one_is_in_use(self):
        started = {o: threading.Event() for o in self.ORIGINS}
        read = tool.ReadAhead(lambda o: started[o].set() or list(o), self.ORIGINS)
        for i, origin in enumerate(self.ORIGINS):
            self.assertEqual(read(origin), list(origin))
            if i + 1 < len(self.ORIGINS):
                self.assertTrue(started[self.ORIGINS[i + 1]].wait(5))

    def test_skipped_cubes_and_errors(self):
        def one(origin):
            if origin == self.ORIGINS[3]:
                raise ValueError("unreadable")
            return list(origin)

        read = tool.ReadAhead(one, self.ORIGINS)
        self.assertEqual(read(self.ORIGINS[0]), [0, 0, 0])
        self.assertEqual(read(self.ORIGINS[2]), [0, 0, 2])  # a restart skips finished cubes
        with self.assertRaisesRegex(ValueError, "unreadable"):
            read(self.ORIGINS[3])


@dataclasses.dataclass(frozen=True)
class FakeReader:
    """Stands in for reader-v3: the tile's own content, plus a bias towards one side."""

    model: object
    preprocessing: str = "tifxyz_robust"
    amp_dtype: object = None


BIAS = torch.linspace(-1, 1, tool.PATCH)[:, None] + torch.linspace(-2, 3, tool.PATCH) ** 2


DEPTH = torch.linspace(0, 2 / len(tool.LAYERS), len(tool.LAYERS))[:, None, None]  # the order of the layers matters


def biased(x):
    """Logits of the made-up reader for tiles of shape (batch, 1, layers, height, width)."""
    return (x.float() * DEPTH).sum(2) + BIAS


def flat_sheet():
    """Points, normals and mask of one flat sheet through the middle of a cube."""
    middle = torch.arange(tool.PATCH).float() - (tool.PATCH - tool.SIDE) / 2
    rows, cols = torch.meshgrid(middle, middle, indexing="ij")
    points = torch.stack((torch.full_like(rows, 128), rows, cols), -1)[None]
    mask = ((points >= 0) & (points <= tool.SIDE - 1)).all(-1)
    return points, torch.tensor([1.0, 0, 0]).expand_as(points), mask


class Readings(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, tool, "dev", tool.dev)
        tool.dev = torch.device("cpu")
        self.raw = np.random.default_rng(0).integers(0, 256, (tool.SIDE,) * 3, np.uint8)
        self.ct = torch.from_numpy(self.raw.astype(np.float32))

    def test_four_readings_average_the_mirrored_views(self):
        seen = []  # what the reader is given in one reading: each view must be turned back to match it
        one = tool.read_ink(FakeReader(lambda x: seen.append(x) or biased(x)), self.ct, *flat_sheet())
        four = tool.read_ink(FakeReader(biased), self.ct, *flat_sheet(), readings=4)
        content = (seen[0] * DEPTH).sum(2)[0, 0]
        torch.testing.assert_close(one[0], torch.sigmoid(content + BIAS), atol=1e-5, rtol=0)
        views = [torch.sigmoid(content + BIAS.flip(f)) for f in ((), (0,), (1,), (0, 1))]
        torch.testing.assert_close(four[0], torch.stack(views).mean(0), atol=1e-5, rtol=0)

    def test_a_cube_gets_as_many_readings_as_asked(self):
        sheet = flat_sheet()
        with (
            mock.patch.object(tool, "predict_surface", lambda *a: ()),
            mock.patch.object(tool, "split_sheets", lambda: sheet),
        ):
            for readings in (1, 4):
                cube = tool.process_cube(None, FakeReader(biased), self.raw, (0, 0, 0), (0, 0), readings=readings)
                ink = tool.read_ink(FakeReader(biased), self.ct, *sheet, readings=readings)
                np.testing.assert_allclose(cube["values"], tool.pack(*tool.splat(ink, *sheet))["values"], atol=1e-6)

    def test_the_fast_modes_read_the_four_views_at_once(self):
        cubes = []
        for name, together in (("exact", 1), ("fast", 4), ("fastest", 4)):
            sizes = []
            reader = FakeReader(lambda x: sizes.append(len(x)) or biased(x))
            with (
                mock.patch.object(fast, "predict_surface", lambda *a: ()),
                mock.patch.object(tool, "split_sheets_fast", flat_sheet),
            ):
                cubes.append(tool.process_cube(None, reader, self.raw, (0, 0, 0), (0, 0), fast.MODES[name], readings=4))
            self.assertEqual((set(sizes), sum(sizes)), ({together}, 4))
            np.testing.assert_allclose(cubes[-1]["values"], cubes[0]["values"], atol=1e-6)


class Tune(unittest.TestCase):
    """fast.tune() on small pieces of villa's model. A renamed class or method in villa must not pass unnoticed."""

    def setUp(self):
        from dinovol_2.model import patch_encode_decode as layers
        from dinovol_2.model import rope

        self.model = torch.nn.Module()
        self.model.backbone = torch.nn.Module()
        self.model.backbone.down_projection = layers.ConvDropoutNormReLU(
            torch.nn.Conv3d, 1, 4, 3, 1, norm_op=layers.LayerNormNd, nonlin=torch.nn.ReLU
        )
        self.model.backbone.rope = rope.RopePositionEmbedding(12, ndim=3)
        self.model.decoder = torch.nn.Conv3d(4, 4, 3)

    def state(self):
        embed, rope = self.model.backbone.down_projection, self.model.backbone.rope
        channels_last = self.model.decoder.weight.is_contiguous(memory_format=torch.channels_last_3d)
        return embed.norm.backend, embed.fuse_norm_relu, channels_last, rope._normalized_axes((18, 18, 18))[0]

    def test_exact_changes_nothing(self):
        before = self.state()
        fast.tune(self.model, fast.MODES["exact"])
        self.assertEqual(self.state()[:3], ("torch", False, False))
        self.assertTrue(torch.equal(self.state()[3], before[3]))

    def test_fast_switches_the_kernels_on(self):
        before = self.state()
        fast.tune(self.model, fast.MODES["fast"])
        self.assertEqual(self.state()[:3], ("triton", True, True))
        self.assertTrue(torch.equal(self.state()[3], before[3]))

    def test_fastest_keeps_the_spacing_of_the_training_window(self):
        rope = self.model.backbone.rope
        trained = rope._normalized_axes((16, 16, 16))[0]
        fast.tune(self.model, fast.MODES["fastest"])
        self.assertEqual(self.state()[:3], ("triton", True, True))
        torch.testing.assert_close(rope._normalized_axes((16, 16, 16))[0], trained)
        wide = rope._normalized_axes((18, 18, 18))[0]
        torch.testing.assert_close(wide[1:-1], trained)  # the same positions, plus one token on each side


class Compile(unittest.TestCase):
    """fast.compile_models() on villa's own forward pass with small parts in it, and a small reader."""

    def test_every_part_is_compiled_and_gives_the_same(self):
        from torch._dynamo.utils import counters
        from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import AtlasMiniH

        class Backbone(torch.nn.Module):
            def forward_features(self, x):
                tokens = torch.nn.functional.avg_pool3d(x, 8).flatten(2).transpose(1, 2)
                return dict(x_norm_patchtokens=tokens.expand(-1, -1, 480) * 2, embed_skips=[x, x + 1, x + 2, x + 3])

        class Decoder(torch.nn.Module):
            def forward(self, ct, tokens, skips):
                return ct * tokens.mean() + skips[2], torch.cat([ct, skips[0], skips[1]], 1)

        class Surface(AtlasMiniH):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.backbone, self.decoder = Backbone(), Decoder()

        class Reader(torch.nn.Module):
            def forward(self, x):
                return x.mean(2) * 2

        surface, reader = Surface(), mock.Mock(model=Reader())
        ct, tile = torch.rand(1, 16, 16, 16), torch.rand(1, 1, 5, 8, 8)
        with torch.inference_mode():
            before = *surface(ct), reader.model(tile)
            with mock.patch.object(torch, "compile", functools.partial(torch.compile, backend="eager")):  # no C++ compiler
                fast.compile_models(surface, reader)
            for run, graphs in ((lambda: surface(ct), 2), (lambda: (reader.model(tile),), 1)):
                counters.clear()
                after = run()
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for a, b in zip(before if graphs == 2 else before[2:], after):
                    self.assertTrue(torch.equal(a, b))


class CubeSize(unittest.TestCase):
    """--cube-size largest: the largest cube within the 2.5 mm of the 3D Ink prize."""

    def setUp(self):
        self.addCleanup(tool.set_side, 256)

    def test_largest_cube_within_the_rule(self):
        for voxel_um, side in ((8.64, 288), (9.362, 264), (9.366, 264), (9.0, 272)):
            self.assertEqual(tool.largest_side(voxel_um), side)
            self.assertLessEqual(side * voxel_um, 2500)
        for voxel_um in (7.9, 2.4, 12.0, 0):  # the models were trained near 8 to 9.4 um
            with self.assertRaises(SystemExit):
                tool.largest_side(voxel_um)

    def test_windows_still_cover_the_cube(self):
        for side, window, stride in ((256, 144, 112), (264, 144, 120), (288, 160, 128)):
            mode = fast.sized(fast.MODES["fastest"], side)
            self.assertEqual((mode.window, mode.stride), (window, stride))
            self.assertEqual(mode.window + mode.stride, side)
            self.assertEqual(mode.window % 16, 0)  # whole tokens
        self.assertEqual(fast.sized(fast.MODES["fastest"], 256), fast.MODES["fastest"])

    def test_the_surface_step_runs_at_every_size(self):
        for side in (264, 288):
            tool.set_side(side)
            ct = torch.from_numpy(np.random.default_rng(1).integers(0, 256, (side,) * 3).astype(np.float32))
            band, normal = fast.predict_surface(FakeSurfaceModel(), ct, torch.ones(3, side, side, side), fast.sized(fast.MODES["fastest"], side))
            self.assertEqual((tuple(band.shape), tuple(normal.shape)), ((side,) * 3, (3, side, side, side)))
            self.assertTrue(torch.isfinite(band).all())

    def test_larger_cubes_blend_and_cover_the_range(self):
        tool.set_side(288)
        origins = tool.grid((640, 384, 300), (0, 600))
        seen = np.zeros((640, 384, 300), bool)
        for origin in origins:
            seen[tuple(slice(a, a + 288) for a in origin)] = True
        self.assertTrue(seen[:600].all() and not seen[600:].any())
        with tempfile.TemporaryDirectory() as folder:
            cubes = Path(folder) / "cubes"
            cubes.mkdir()
            for origin in origins:  # the same ink everywhere: blending must return it, up to 8-bit rounding
                full = np.ones((288,) * 3, bool)
                tool.save_atomic(tool.cube_path(cubes, origin), dict(sheets=np.array(1), mask_bits=np.packbits(full), values=np.full(full.size, 0.5, np.float32)))
            tool.write_zarr(Path(folder) / "ink.zarr", cubes, origins, (640, 384, 300), 8.64)
            for name, chunk in files(Path(folder) / "ink.zarr/0").items():
                if name[0] != ".":
                    self.assertTrue(set(chunk) <= {0, 128}, name)

    def test_a_saved_compiled_function_does_not_reset_the_size(self):
        """Numba imports the tool by name when it loads `link` from its cache, also while the tool runs as __main__."""
        call = "a = np.zeros((4, 4, 24), np.float32); tool.link(a, a, a, a, np.ones((4, 4), np.int64), 2.0, 1.2)\n"
        save = "import numpy as np, incrop_3d_ink as tool\n" + call
        load = (
            "import sys, types, numpy as np\n"
            "tool = sys.modules['__main__'] = types.ModuleType('__main__'); tool.__file__ = sys.argv[1]\n"
            "text = open(tool.__file__).read().replace('if __name__ == \"__main__\":', 'if False:')\n"
            "exec(compile(text, tool.__file__, 'exec'), tool.__dict__)\n"
            "tool.set_side(288)\n" + call + "print(tool.SIDE, tool.fast.SIDE)\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            for name in ("incrop_3d_ink.py", "fast.py", "fetch_weights.py", "ink3d_lift.py"):
                shutil.copy(Path(tool.__file__).parent / name, folder)
            env = {k: v for k, v in os.environ.items() if k != "NUMBA_CACHE_DIR"}  # look where Numba saves by default
            for code in (save, load):
                command = [sys.executable, "-c", code, str(Path(folder) / "incrop_3d_ink.py")]
                run = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(list(Path(folder).glob("__pycache__/*.nbc")), "Numba saved nothing, so this tests nothing")
        self.assertEqual(run.stdout.split(), ["288", "288"])

    def test_empty_parts_are_counted_at_every_size(self):
        for side in (256, 264, 288):
            raw = np.ones((side,) * 3, np.uint8)
            raw[: side // 2, : side // 2, : side // 2] = 0
            self.assertEqual(tool.empty_octants(raw), 1)


class SlopeReader(torch.nn.Module):
    """Stands in for the ink reader. Its answer changes if the layers or the picture are turned or mirrored."""

    def forward(self, x):
        across, along = torch.linspace(-1, 1, 17)[:, None, None], torch.linspace(-1, 1, x.shape[-1])
        return ((x[:, 0] * across).mean(1) + 0.3 * x[:, 0, 8] + along + 2 * along * along[:, None])[:, None]


def bent_sheets(side):
    """A made-up scan of bent sheets, 14 voxels apart, with an empty corner."""
    z, y, x = np.meshgrid(*[np.arange(side)] * 3, indexing="ij")
    depth = x + 0.15 * y + 6 * np.sin(z / 30) + 3 * np.sin(y / 17)
    scan = 110 + 90 * np.sin(2 * np.pi * depth / 14) + 25 * np.sin(z / 5) * np.sin(y / 7)
    scan[:20, :30] = 0
    return scan.clip(0, 255).astype(np.uint8)


class Lift(unittest.TestCase):
    """--method lift, by Yupeng Tang."""

    # Means over blocks of 32 voxels, from ink3d_lift.py of vesuvius-3d-ink at ed4f05e with the same scan and reader
    INK = """0.18892 0.20587 0.19614 0.46343 0.49576 0.46993 0.43371 0.46076 0.43162 0.46357 0.49649 0.4716
        0.48227 0.5077 0.45816 0.48049 0.49639 0.45642 0.40561 0.45039 0.43373 0.46514 0.49538 0.46667
        0.49159 0.51868 0.48145"""
    VALID = """0.40741 0.43282 0.40286 0.95596 0.98413 0.94645 0.94124 0.96796 0.93269 0.94533 0.98951 0.9531
        0.95331 1.0 0.93833 0.94771 0.98463 0.95074 0.87681 0.96676 0.93306 0.94562 0.98431 0.95365 0.93354
        0.96966 0.93558"""

    BACK = """0.17844 0.19351 0.18591 0.46789 0.49779 0.46973 0.49066 0.51593 0.48474 0.45879 0.49436 0.4725
        0.48941 0.50286 0.47231 0.47672 0.48774 0.44542 0.46184 0.50827 0.50042 0.45768 0.4981 0.48075
        0.42657 0.46173 0.43826"""  # ink, seen from the other side

    def setUp(self):
        self.enterContext(mock.patch.object(tool, "dev", torch.device("cpu")))
        self.addCleanup(tool.set_side, 256)
        tool.set_side(96)

    def test_same_ink_as_the_original(self):
        import ink3d_lift

        lift = ink3d_lift.Lift(SlopeReader(), "cpu", amp=False, **ink3d_lift.OPTS)
        back = lift.one(bent_sheets(96), np.array([0, -0.6, -0.8]))  # first, so that a trace of it would show in the next
        ink = lift.one(bent_sheets(96), np.array([0, 0.6, 0.8]))
        for name, got, expected in (("back", back, self.BACK), ("ink", ink, self.INK), ("valid", lift.valid, self.VALID)):
            got = torch.nn.functional.avg_pool3d(got[None, None], 32).flatten().numpy()
            np.testing.assert_allclose(got, np.array(expected.split(), float), atol=2e-3, err_msg=name)  # rounding differs with the number of threads

    def test_the_settings_are_the_authors(self):
        """The scores are those of these settings. A small made-up cube does not show most of them."""
        author = dict(flip_w=True, mirror=False, rot180=True, step=4, tile=256, anch=0.03, weigh=True, smax=96, cg=30, fmad=True)
        self.assertEqual((tool.ink3d_lift.OPTS, tool.ink3d_lift.MIN_FILL), (author, 0.05))

    def test_nothing_passes_from_one_cube_to_the_next(self):
        """Papyrus on one side only: the surfaces on the other side are not read, and must not keep the last cube's ink."""
        z, y, x = np.mgrid[:96, :96, :96]
        side, outward = bent_sheets(96) * (0.6 * y + 0.8 * x < 45).astype(np.uint8), np.array([0, 0.6, 0.8])
        reader = tool.load_lift(SimpleNamespace(model=SlopeReader()))
        alone = reader.one(side, outward), reader.valid
        reader.one(bent_sheets(96), outward)
        after = reader.one(side, outward), reader.valid
        for a, b in zip(alone, after):
            self.assertTrue(torch.equal(a, b))

    def test_a_cube_file_holds_that_ink(self):
        """Outward is from the scroll centre to the middle of the cube, at the height of its middle slice. Only the side counts."""
        reader, raw = tool.load_lift(SimpleNamespace(model=SlopeReader())), bent_sheets(96)
        # One centre per slice, on the other side at slice 0. At the middle slice it lies between the cube's corner and middle
        beyond = 10 * (45 - np.arange(96))
        centre = np.array([1048, 2048]) + beyond[:, None] * np.array([0.6, 0.8])
        result = tool.lift_cube(reader, raw, (500, 1000, 2000), centre)
        tool.save_atomic(tool.cube_path(self.enterContext(tempfile.TemporaryDirectory()), (500, 1000, 2000)), result)
        mask = np.unpackbits(result["mask_bits"]).astype(bool).reshape(96, 96, 96)
        self.assertFalse(mask[raw == 0].any())  # 0 in the output means: no papyrus here
        ink = np.zeros(mask.shape, np.float32)
        ink[mask] = result["values"]
        expected = reader.one(raw, np.array([0, 0.6, 0.8])) / reader.valid.clamp_min(1e-6)
        np.testing.assert_allclose(ink[mask], expected.numpy()[mask], atol=1e-3)
        self.assertGreater(mask.mean(), 0.8)

    def test_hardly_any_papyrus(self):
        reader, raw = tool.load_lift(SimpleNamespace(model=SlopeReader())), np.zeros((96,) * 3, np.uint8)
        raw[:10, :10, :10] = 99
        self.assertEqual(int(tool.lift_cube(reader, raw, (0, 0, 0), [500, 500])["sheets"]), 0)
        raw[:, :, :20] = 99  # no texture, so no direction of the sheets
        result = tool.lift_cube(reader, raw, (0, 0, 0), [500, 500])
        self.assertEqual(int(result["sheets"]), 1)  # a fifth of the cube is enough
        self.assertTrue(np.isfinite(result["values"]).all())

    def test_invalid_numbers_stop_the_run(self):
        """Blended, they would erase the ink of the neighbouring cubes without a word."""
        broken = lambda x: torch.full((len(x), 1, 256, 256), float("nan"))  # noqa: E731
        reader = tool.load_lift(SimpleNamespace(model=SlopeReader()))
        reader.nets = [broken]
        with self.assertRaisesRegex(SystemExit, r"\(128, 0, 0\)"):
            tool.lift_cube(reader, bent_sheets(96), (128, 0, 0), [500, 500])

    def test_a_cube_on_the_scroll_centre(self):
        """It has no outward side, so any fixed one will do: +x, as in the original."""
        reader = tool.load_lift(SimpleNamespace(model=SlopeReader()))
        result, right = (tool.lift_cube(reader, bent_sheets(96), (0, 0, 0), [48, x]) for x in (48, -500))
        np.testing.assert_array_equal(result["values"], right["values"])


class CommandLine(unittest.TestCase):
    """main() with made-up models and scans."""

    def setUp(self):
        self.addCleanup(tool.set_side, 256)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("reader", "surface", "backbone"):
            (self.root / name).write_text(name)
        self.levels = {"0": np.full((1024, 512, 512), 9, np.uint8), "1": np.full((512, 256, 256), 9, np.uint8)}
        self.centres, self.readings, self.shapes = {}, None, set()
        self.lifted = {}

    def umbilicus(self, **data):
        path = self.root / f"umbilicus{len(list(self.root.glob('umb*')))}.json"
        path.write_text(json.dumps(data))
        return str(path)

    def main(self, *args, out="out"):
        """Run the command line. Returns what it printed."""
        weights = [w for name in ("reader", "surface", "backbone") for w in (f"--{name}", str(self.root / name))]
        argv = ["tool", "--volume", "scan.zarr", "--device", "cpu", "--out", str(self.root / out), *weights, *args]

        def process_cube(surface_model, reader, raw, origin, centre, mode=None, readings=1):
            self.centres[origin], self.readings = np.broadcast_to(centre, (tool.SIDE, 2)), readings
            self.shapes, self.mode = self.shapes | {raw.shape}, mode
            return fake_cube(origin) if tool.SIDE == 256 else dict(sheets=np.array(0))

        def lift_cube(reader, raw, origin, centre):
            self.lifted[origin] = np.broadcast_to(centre, (tool.SIDE, 2))[128].tolist()
            return fake_cube(origin)

        printed = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(tool, "lift_cube", lift_cube, create=True),
            mock.patch.object(tool, "load_lift", lambda *a: None, create=True),
            mock.patch.object(tool, "load_surface_model", lambda *a: None),
            mock.patch.object(tool, "load_reader", lambda *a: None),
            mock.patch.object(tool, "process_cube", process_cube),
            mock.patch("vesuvius.ink_detection.volume_io.open_volume", lambda path, level: self.levels[str(level)]),
            contextlib.redirect_stdout(printed),
            contextlib.redirect_stderr(printed),
        ):
            tool.main()
        return printed.getvalue()

    def refused(self, reason, *args, **options):
        with self.assertRaises(SystemExit) as stop:
            self.main(*args, **options)
        if reason:
            self.assertIn(reason, str(stop.exception))

    def test_z_range(self):
        centre = self.umbilicus(centre_yx=[100, 200])
        printed = self.main("--level", "1", "--z-range", "0", "512", "--umbilicus", centre)
        self.assertIn("3 cubes done", printed)
        self.assertNotIn("warning", printed)
        self.assertTrue(files(self.root / "out/ink.zarr"))
        self.assertEqual(self.centres[128, 0, 0][0].tolist(), [100, 200])

    def test_a_cube_given_twice_is_computed_once(self):
        """Also when the file of the first is still being written as the second comes up."""
        save, cube = tool.save_atomic, ("--origin", "0", "0", "0")
        with mock.patch.object(tool, "save_atomic", lambda *a: time.sleep(0.3) or save(*a)):
            printed = self.main(*cube, *cube, "--umbilicus", self.umbilicus(centre_yx=[100, 200]))
        self.assertIn("(1 computed", printed)

    def test_control_points_are_level_0_voxels(self):
        points = [dict(z=0, y=0, x=400), dict(z=1024, y=1024, x=400)]
        self.main("--level", "1", "--z-range", "0", "512", "--umbilicus", self.umbilicus(control_points=points))
        self.assertEqual(self.centres[128, 0, 0][0].tolist(), [128, 200])
        far = self.umbilicus(centre_yx=[9000, 9000])
        self.assertIn("outside the scan", self.main("--origin", "0", "0", "0", "--umbilicus", far, out="far"))

    def test_z_range_needs_a_centre_from_elsewhere(self):
        self.refused("", "--z-range", "0", "512")
        estimated = self.umbilicus(centre_yx=[1, 2], method="least squares", origins=[[0, 0, 0], [128, 0, 0]])
        self.refused("estimated from several cubes", "--z-range", "0", "512", "--umbilicus", estimated)
        self.main("--origin", "0", "0", "0", "--umbilicus", estimated)  # fine for a hand-made list of cubes

    def test_reserved_region_is_refused(self):
        entry = json.loads((tool.HERE / "reserved_bounds.json").read_text())["volumes"][0]
        shape, centre = entry["shape_zyx"], self.umbilicus(centre_yx=[1, 2])
        zeros = np.uint8(0)
        self.levels = {"0": np.broadcast_to(zeros, shape), "1": np.broadcast_to(zeros, [v // 2 for v in shape])}
        box = ("--box", "0", "256", "0", "256", "--umbilicus", centre)
        for level, top in (("0", shape[0]), ("1", shape[0] // 2)):
            self.refused("reserved", "--level", level, "--z-range", str(top - 256), str(top), *box, out="r" + level)
        self.main("--z-range", "0", "256", *box)

    def test_missing_data_is_reported(self):
        self.levels["0"][:128, :128, :128] = 0
        self.levels["0"][512:, 256:, 256:] = 0
        printed = self.main("--z-range", "0", "1024", "--umbilicus", self.umbilicus(centre_yx=[1, 2]))
        self.assertIn("3 empty", printed)
        self.assertRegex(printed, r"[1-9]\d* cubes were partly all zero")

    def test_readings(self):
        cube = ("--origin", "0", "0", "0", "--umbilicus", self.umbilicus(centre_yx=[1, 2]))
        self.main(*cube)
        self.assertEqual(self.readings, 1)  # unless asked
        self.refused("readings", *cube, "--readings", "4")
        self.main(*cube, "--readings", "4", out="four")
        self.assertEqual(self.readings, 4)

    def test_largest_cubes(self):
        centre = self.umbilicus(centre_yx=[1, 2])
        cube = ("--origin", "0", "0", "0", "--umbilicus", centre)
        self.main(*cube)
        self.assertEqual(self.shapes, {(256,) * 3})  # unless asked
        settings = json.loads((self.root / "out/settings.json").read_text())
        self.assertEqual(settings.pop("cube"), 256)
        (self.root / "out/settings.json").write_text(json.dumps(settings))
        self.main(*cube)  # a folder from before this option stays valid
        slim = fast.MODES["fastest"]._replace(fused=False, rope_tokens=None)  # runs without a GPU or a real model
        self.enterContext(mock.patch.dict(fast.MODES, fastest=slim))
        large = ("--cube-size", "largest", "--speed", "fastest")
        self.refused("voxel", *cube, *large, out="a")  # the default voxel size may be wrong for this scan
        self.refused("fastest", *cube, "--cube-size", "largest", "--voxel-um", "8.64", out="b")
        self.shapes = set()
        self.main(*cube, *large, "--voxel-um", "8.64", out="c")
        self.assertEqual((self.shapes, self.mode.window), ({(288,) * 3}, 160))
        tool.set_side(256)  # main() runs once per process
        self.main(*cube, *large, "--voxel-um", "9.366", out="d")
        self.assertEqual(self.mode.window, 144)
        tool.set_side(256)
        self.refused("cube", *cube, "--speed", "fastest", "--voxel-um", "8.64", out="c")
        self.refused("leaves the volume", "--origin", "0", "0", "240", "--umbilicus", centre, *large, "--voxel-um", "8.64", out="e")
        self.main("--z-range", "0", "512", "--umbilicus", centre, *large, "--voxel-um", "8.64", out="f")

    def test_compile(self):
        cube = ("--origin", "0", "0", "0", "--umbilicus", self.umbilicus(centre_yx=[1, 2]))
        self.enterContext(mock.patch.dict(fast.MODES, fastest=fast.MODES["fastest"]._replace(fused=False, rope_tokens=None)))
        compiled = self.enterContext(mock.patch.object(fast, "compile_models"))
        self.main(*cube, "--speed", "fastest")
        compiled.assert_not_called()  # unless asked
        settings = json.loads((self.root / "out/settings.json").read_text())
        self.assertIs(settings.pop("compile"), False)
        (self.root / "out/settings.json").write_text(json.dumps(settings))
        self.main(*cube, "--speed", "fastest")  # a folder from before this option stays valid
        self.refused("compile", *cube, "--speed", "fastest", "--compile")
        self.refused("fastest", *cube, "--compile", out="b")
        self.main(*cube, "--speed", "fastest", "--compile", out="c")
        compiled.assert_called_once()

    def test_lift(self):
        cube = ("--origin", "0", "0", "0", "--umbilicus", self.umbilicus(centre_yx=[1, 2]))
        self.main(*cube)
        self.assertEqual(self.lifted, {})  # unless asked
        settings = json.loads((self.root / "out/settings.json").read_text())
        self.assertEqual(settings.pop("method"), "sheets")
        (self.root / "out/settings.json").write_text(json.dumps(settings))
        self.main(*cube)  # a folder from before this option stays valid
        lift = ("--method", "lift")
        self.refused("method", *cube, *lift)
        for name in ("surface", "backbone"):  # it needs neither
            (self.root / name).unlink()
        self.centres = {}
        slanted = self.umbilicus(control_points=[dict(z=0, y=0, x=400), dict(z=1024, y=1024, x=400)])
        printed = self.main("--z-range", "0", "512", "--umbilicus", slanted, *lift, out="a")
        self.assertIn("128 voxels more", printed)  # the ends of the range are only partly covered
        self.assertEqual((self.lifted[0, 0, 0], self.lifted[256, 0, 0]), ([128, 400], [384, 400]))
        self.assertEqual(self.centres, {})  # the other method did not run
        self.assertTrue(files(self.root / "a/ink.zarr"))
        self.refused("--umbilicus", "--origin", "0", "0", "0", *lift, out="b")
        self.refused("2.5 mm", *cube, *lift, "--voxel-um", "9.8", out="b")
        for other in (("--speed", "fastest"), ("--readings", "4"), ("--cube-size", "largest"), ("--compile",)):
            with self.subTest(other):
                self.refused(other[0], *cube, *lift, *other, out="c")

    def test_other_settings_need_another_folder(self):
        one, two = self.umbilicus(centre_yx=[1, 2]), self.umbilicus(centre_yx=[1, 3])
        cube = ("--origin", "0", "0", "0", "--umbilicus")
        self.main(*cube, one)
        self.main(*cube, one, "--origin", "128", "0", "0")  # more cubes are fine
        self.refused("centre", *cube, two)
        self.refused("speed", *cube, one, "--speed", "original")
        (self.root / "reader").write_text("another reader")
        self.refused("weights", *cube, one)
        (self.root / "out/settings.json").unlink()
        self.refused("no settings.json", *cube, one)
        grid = ("--z-range", "0", "256", "--umbilicus", one)  # a finished z-range keeps no cube files
        self.main(*grid, out="grid")
        (self.root / "grid/settings.json").unlink()
        self.refused("no settings.json", *grid, "--readings", "4", out="grid")

    def test_a_crash_while_saving_settings_does_not_block_a_restart(self):
        def torn(path, text, *args, **kwargs):
            with open(path, "w") as f:
                f.write(text[: len(text) // 2])
            raise KeyboardInterrupt

        cube, given = ("--origin", "0", "0", "0"), ("--umbilicus", self.umbilicus(centre_yx=[1, 2]))
        found = dict(centre_yx=[1, 2], conditioning=1, split_half_centres=[[1, 2], [1, 2]])
        self.main(*cube, *given, out="finished")
        for out, centre in (("finished", given), ("new", given), ("estimated", ())):
            with self.subTest(out), mock.patch.object(tool, "estimate_centre", lambda *a: found):
                with (
                    mock.patch.object(Path, "write_text", torn),
                    mock.patch.object(tool.os, "replace", side_effect=KeyboardInterrupt),
                    contextlib.suppress(KeyboardInterrupt),
                ):
                    self.main(*cube, *centre, out=out)
                self.main(*cube, *centre, out=out)


class Trap:
    """A model file with this inside runs open(path, "w") when it is loaded carelessly."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return open, (self.path, "w")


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
        for wrong in ({}, {"control_points": []}, {"center": [1, 2]}):
            with self.assertRaisesRegex(SystemExit, "neither"):
                self.umbilicus(wrong, 0)

    def test_a_reader_file_cannot_run_code(self):
        torch.save(dict(model=Trap(str(self.root / "trap"))), self.root / "reader.pth")
        printed = io.StringIO()
        with self.assertRaises(pickle.UnpicklingError), contextlib.redirect_stdout(printed):
            tool.load_reader(self.root / "reader.pth")
        self.assertFalse((self.root / "trap").exists())
        self.assertIn("not the reader-v3.pth", printed.getvalue())  # said before the file is opened


class CompareModes(unittest.TestCase):
    def test_same_scores_as_the_original_benchmark(self):
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[:300, :500]
        ink, use = np.sin(yy / 40) * np.cos(xx / 55) > 0.4, xx % 350 < 200
        maps = dict(one=np.round(ink + rng.normal(size=ink.shape), 1), two=ink * rng.random(ink.shape))  # with ties
        theirs = benchmark.score(maps, ink, use, ours="one", rounds=40)
        ours = compare_modes.score(maps, ink, use, "one", side=64, rounds=40)
        self.assertEqual({name: dict(auc=v["auc"], ci95=v["ci95"]) for name, v in ours.items()}, {n: theirs[n] for n in maps})
        loss, gain = theirs["mesh_free_minus"]["two"], ours["two"]["auc_minus_reference"]
        self.assertEqual(gain, dict(delta=-loss["delta"], ci95=[-v for v in reversed(loss["ci95"])]))


if __name__ == "__main__":
    unittest.main()
