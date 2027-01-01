# incrop-3d-ink-fast: 3D ink from small CT crops, without a mesh, faster

This is a fork of [Grudgeboy/incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink) by Jamie McAllister. The default method, its choice of models and the benchmark are Jamie's. This fork adds:

- **`--method lift`** (new, December 31): Yupeng Tang's method from [vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink), with the reader of this tool and in this tool's command. **On each of the four scrolls we tested, it has the highest score of all the settings of this tool that we scored there, and it is the fastest.** It needs no surface model. The default is still the method of the original. See [Yupeng Tang's method](#yupeng-tangs-method---method-lift).
- **`--speed`**: with `fastest`, the same models run 3 to 4 times faster on the same GPU. The default, `exact`, finds the same sheets as the original, with ink values that differ by less than 0.0000005. The original's own values vary almost that much from run to run. We compared 62 of the 367 benchmark cubes.
- **`--readings 4`**: averages four mirrored readings of every tile, with villa's own mirror averaging. It is slower. The ink agrees slightly better with the official ink maps on two published lines; against human labels the gain is not clear.
- **`--cube-size largest`**: reads cubes of up to 2.5 mm, the most that the 3D Ink prize allows, instead of 2.2 to 2.4 mm. The ink agrees clearly better with the official ink maps on two published lines. It is slower. See [Larger cubes](#larger-cubes).
- **`--compile`**: makes `fastest` about 1.2 times faster again, after a slower first cube. The output changes: 113 of the 367 benchmark cubes get a different number of sheets, and against human labels the AUC changes by less than 0.002. See [Compiling](#compiling).
- **`--z-range`**: one command lays out the cubes for part of a scan, blends them while it runs and writes one OME-Zarr. It deletes cube files that it no longer needs. Like the original, it continues after a crash.

| Setting | Seconds per cube | Speed-up (95% interval) | Speed-up without the original's pauses | AUC PHerc1447 | AUC PHerc0841 |
|---|---|---|---|---|---|
| `--speed original` | 13.2 | 1 | | 0.811 | 0.858 |
| `--speed exact` (default) | 8.7 | 1.50 (1.48 to 1.55) | 1.39 | as `original` | as `original` |
| `--speed fast` | 5.4 | 2.42 (2.40 to 2.47) | 2.24 | 0.811 | 0.857 |
| `--speed fastest` | 3.3 | 3.99 (3.95 to 4.05) | 3.70 | 0.812 | 0.858 |
| `--speed fastest --readings 4` | 5.0 | 2.65 (2.59 to 2.71) | 2.45 | 0.814 | 0.868 |

Measured on an RTX 3070 desktop under WSL2 with nothing else running. The times are medians over 24 cubes, 12 from each strip. Every setting ran on the same cubes, in rotating order. They include reading the scan and saving the cube. They leave out the first cube of each run, loading the models, and the final blending into one Zarr. Larger cubes were timed separately: see [Larger cubes](#larger-cubes).

**Newer than this table:** the tool now reads the next cube and saves the last one while the GPU works, splits the surface into sheets in fewer steps and, in `fast` and `fastest`, reads the four mirrored views together. We compared both versions on another set of 24 cubes, six from each of four scrolls. `fastest` wrote the same files, bit for bit, and went from 3.3 to 3.0 seconds per cube (1.12 times faster). The largest cubes with four readings went from 6.2 to 5.3 seconds (1.17 times), with the same voxels and no ink value more than 0.0005 away. The first cube of each run is not timed ([speedups.json](benchmark/results/speedups.json)). The other tables and the text here still show the older times, except under [Compiling](#compiling) and [Yupeng Tang's method](#yupeng-tangs-method---method-lift). You can continue a run that an older version started; with `--readings 4`, its later cubes then differ by up to that 0.0005.

**Other scrolls:** we also ran the untouched original tool against `fastest` on six cubes from each of four scrolls and timed the last five. `fastest` was 4.1 times faster on PHerc1447 and 4.0 times on PHerc0841, PHerc0343 and PHerc0306B ([four_scrolls.json](benchmark/results/four_scrolls.json)). We checked accuracy against ink labels on the first two only.

**Expect less in a long job.** Each timed process ran seven cubes. Over the whole PHerc0841 strip, 219 cubes in one run, `fastest` took 4.0 seconds per cube and the original tool 13.4: 3.3 times faster. That run saved its cubes on a slower disk, which explains about 0.2 seconds of the difference. The original sleeps about 1 second per cube to protect the display driver, and it also checks the GPU's temperature and clears its memory after every cube. The faster modes check the temperature every 20 seconds. The final blending is the same step in every mode. On the slow disk it took 270 seconds, so that job as it ran was 2.6 times faster than the original on a normal disk. On a normal disk, the blending took 56 seconds in another run of `fastest`, which would make the whole job about 3.2 times faster.

The AUCs use all 367 cubes of the benchmark below. `exact` was not scored on its own. The full results are in [timing.json](benchmark/results/timing.json) and [modes.json](benchmark/results/modes.json). Each AUC has a 95% interval of about ±0.05, so this benchmark does not show that any setting in this table reads ink better than another. See [Speed modes](#speed-modes) for the differences.

Everything below is the original README, updated where this fork differs.

---

Finds ink in 8-9.4 um scans of Herculaneum scrolls using nothing but a 256^3 crop of raw CT (2.2-2.4 mm). It predicts the papyrus surface inside the crop, separates the sheets, flattens each one, reads it with an existing 2D ink model, and writes the ink back in 3D. This is the default method; `--method lift` [works differently](#yupeng-tangs-method---method-lift).

**No mesh, no segmentation and no new training.** It joins public models that were not built to work together.

![Summary](dec31_summary_figure.png)

## Results

AUC for telling inked from blank papyrus (0.5 = chance). Every method gets the same 256^3 cubes, surface points and scoring. No ink model here was trained on either scroll.

| Method | PHerc1447 (8.64 um) | PHerc0841 (9.366 um) |
|---|---|---|
| stos, official 3D model (128 / 256 crop) | 0.51 / 0.48 | 0.56 / 0.58 |
| Lift9 v11a, 9 um 3D model (128 / 256 crop) | 0.52 / 0.54 | 0.53 / 0.56 |
| **This tool, no mesh** | **0.81** [0.78, 0.84] | **0.86** [0.82, 0.89] |
| Same 2D reader on the published mesh, same cubes | 0.81 [0.78, 0.84] | 0.88 [0.84, 0.92] |

Brackets are 95% intervals. Against the best public 3D result when the original was released (December 13, 2026), the gain was +0.27 [0.23, 0.30] on PHerc1447 and +0.28 [0.21, 0.36] on PHerc0841. `--method lift` does better: see [Yupeng Tang's method](#yupeng-tangs-method---method-lift).

stos was trained on 2.4 um scans, so 8-9 um input is outside its intended range. Lift9 v11a is a fine-tune made for this resolution.

### Yupeng Tang's method: `--method lift`

[vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) by Yupeng Tang, first released on December 23, 2026, also finds ink without a mesh, and it needs no surface model. It was more accurate and faster than this tool, so we added the method, with credit and under its MIT licence:

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python incrop_3d_ink.py \
    --volume /path/to/scan.zarr --voxel-um 9.366 --umbilicus umbilicus.json \
    --z-range 13568 14080 --box 2304 3072 2176 2944 --method lift --out out/
```

| | Line of PHerc0343 | Line of PHerc0306B | AUC PHerc1447 | AUC PHerc0841 | Seconds per cube |
|---|---|---|---|---|---|
| **This tool, `--method lift`** | **0.942** | **0.904** | **0.836** | **0.887** | **1.2** |
| This tool, `--speed fastest --cube-size largest --readings 4` | 0.877 | 0.868 | 0.821 | 0.870 | 5.3, or 4.3 with `--compile` (earlier test) |
| This tool, `--speed fastest` | 0.817 | 0.836 | 0.812 | 0.858 | 3.1, or 2.5 with `--compile` (earlier test) |
| `vesuvius-3d-ink` itself at `ed4f05e`, with our reader | 0.942 | 0.904 | 0.836 | 0.884 | 1.1, without reading the scan and saving |

![Two published lines: the published ink map, the tool's ink with --speed fastest, and with --method lift](lift.png)

- **How it works:** it takes the direction of the papyrus from the texture of the scan, lays a stack of curved surfaces through the cube, reads 17 layers around each surface with the ink reader, and writes the ink back between the surfaces. It does not separate the sheets.
- **The lines** are the correlation with a published ink map, as explained under [Larger cubes](#larger-cubes). The same ink reader made that map, on a mesh. In the picture, each row is scaled from the 5th to the 99.5th percentile of its own ink.
- **Against `--speed fastest`:** +0.125 (95% interval 0.092 to 0.156) and +0.068 (0.042 to 0.101) on the lines, +0.023 (-0.003 to 0.055) on PHerc1447 and +0.029 (0.001 to 0.060) on PHerc0841. So the gain is clear on the lines, small on PHerc0841 and not clear on PHerc1447. We wrote down the rule for adding the method before we ran our version of it, but after we had scored the original, so it mainly checks that our version works as well.
- **Speed:** 2.5 times faster than `--speed fastest`. Both ran on the same six cubes from each of the four scrolls, in alternating order, on an RTX 3070 with nothing else running. The times are medians over the last five cubes of each run, and include reading the scan and saving the cube.
- **The settings are its author's**, the same for every scroll. They were chosen on labels of the two strips, so expect less than the AUCs here on other scrolls.
- **Differences from the original:** we use reader-v3, the reader of this tool, instead of its default argus-v3. We blend the cubes with this tool's window, and we divide by the method's weights in each cube, not after blending. The scores above include both. On a real cube, on the CPU, our copy and the original gave the same ink, bit for bit.
- **What it needs:** `--umbilicus`, because without a surface model it cannot estimate the scroll centre. It uses the centre only to decide which side of the papyrus faces outward. For the AUCs on the two strips we gave it the centre that the default method had estimated from many cubes, which a run for the 3D Ink prize could not use. It uses cubes of 256 voxels and does not go with `--speed`, `--readings`, `--cube-size` or `--compile`.
- **Reading: a small gain on single letters, none shown on whole lines.** In a blind test, an AI model read 56 letters, each four times: the 22 letters of the two lines above and 34 letters of PHerc0841 from the data set [herculaneum-strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips). Of 224 answers, 115 were right from `--method lift`, 88 from `--speed fastest`, 80 from `--speed fastest --cube-size largest --readings 4`, and 176 from the published map of the lines and the labels of the data set. The gain over `fastest` is 27 (95% interval 3 to 51). It is in the first choice only: the letter was among the first three choices about equally often (150 and 153). In whole lines, 25 of 44 letters were right from `lift` and 29 from `fastest`. We have not tested it with people.

The numbers are in [lift.json](benchmark/results/lift.json) and [other_tests.json](benchmark/results/other_tests.json), except those of the reading test, which are only here.

Use the default method to keep the method and the output of the original.

## Limits

The numbers in this section are for the default method, not for `--method lift`.

- **It does not produce readable text on its own yet.** In AI-assisted readings made before viewing the label shapes, with letter positions already known, one letter was read with confidence on PHerc1447 (of about five) and two on PHerc0841 (of three labelled). They were never next to each other.
- **It does not always match a published mesh.** Outside the surface model's training regions, PHerc0841 scores 0.038 lower than the mesh [0.005 to 0.086 lower].
- **Sheets are missed in damaged papyrus.** Coverage is 97% on PHerc1447 but 85% on PHerc0841.
- **It is still slow for whole scrolls.** The original takes about 10.9 s per cube on a laptop RTX 5070 Ti. See [Speed modes](#speed-modes) for this fork on an RTX 3070.
- **The evidence is small:** two strips on two scrolls, with eight labelled letters or so. The 2D reader sets the ceiling.
- The published mesh was used to choose which cubes to run and to score them, never inside the tool.

[TRAINING_OVERLAP.md](TRAINING_OVERLAP.md) lists what every model was trained on and the scores with overlapping regions removed.

## Install

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and [villa](https://github.com/ScrollPrize/villa). Our runs of the default method reserved about 4 GB of GPU memory. Tested on Ubuntu 24.04 under WSL2 with villa commit `f182f60`. On December 31 we followed the steps below in an empty folder, with the version before `--method lift`, on a computer that already had the Ubuntu packages except `ninja-build`: the tests passed, and six cubes had the same ink as in our older installation, within 0.0000003.

The first `uv run` compiles three C++ packages of villa. They need a C++23 compiler (g++ 13 or later) and system libraries that uv does not install. On Ubuntu:

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    build-essential curl git libblosc-dev libblosc2-dev libboost-dev libceres-dev libconcurrentqueue-dev \
    libcurl4-openssl-dev libeigen3-dev libjpeg-dev liblz4-dev libopencv-contrib-dev libopencv-dev libpng-dev \
    libsqlite3-dev libsuitesparse-dev libtiff-dev libzstd-dev ninja-build nlohmann-json3-dev pkg-config \
    qt6-base-dev zlib1g-dev
```

The build can use all memory of a computer with 16 GB and then hardly moves. Limit it before the first `uv run`:

```bash
export UV_CONCURRENT_BUILDS=1 CMAKE_BUILD_PARALLEL_LEVEL=3
```

The finished environment takes about 8 GB. Then get the code:

```bash
git clone https://github.com/ScrollPrize/villa
git -C villa checkout f182f60
git clone https://github.com/altock/incrop-3d-ink-fast
cd incrop-3d-ink-fast
export VILLA_DIR="$PWD/../villa"
```

Then download the weights (about 0.5 GB):

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python fetch_weights.py
```

| File in `weights/` | Source | Licence |
|---|---|---|
| `reader-v3.pth` | [domenicor046/reader-v3](https://huggingface.co/domenicor046/reader-v3) | MIT |
| `atlas-mini-h.safetensors` | [AlexSychovUN/atlas-mini-h-allowed](https://huggingface.co/AlexSychovUN/atlas-mini-h-allowed) | MIT |
| `dinovol_teacher_backbone.pt` | [DINOvol checkpoint](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000) | None stated |

Versions are pinned and checksums are verified. Only the 256 MB that is needed is read from the 2.6 GB DINOvol checkpoint, and no code stored in it is run. The tool also refuses a reader file that holds code, and warns if it is not the pinned one.

## Use

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python incrop_3d_ink.py \
    --volume /path/to/scan.zarr --voxel-um 9.366 \
    --origin 13568 2432 2304 --origin 13568 2432 2432 --out out/
```

| Output | Content |
|---|---|
| `out/ink.zarr` | OME-Zarr in scan coordinates, uint8. 0 = no sheet, 1-255 = ink probability. With `--method lift`, 0 = no papyrus, or not covered |
| `out/umbilicus.json` | Estimated scroll centre and its quality checks |
| `out/cubes/` | One file per finished cube. A rerun skips them, so a crash loses at most two cubes |

- **A z-range:** see [Cover a z-range](#cover-a-z-range).
- **Scroll centre:** it only decides which side of each sheet is the recto. By default it is estimated from the predicted surfaces, which needs cubes that see the scroll from different directions. For one or two cubes, and always with `--method lift`, pass `--umbilicus`. An estimate from many cubes does not fit the rule of the 3D Ink prize that each cube is read on its own: use `--umbilicus` there too.
- **Overlap:** space the cubes 128 voxels apart for smooth blending.
- **Reserved regions:** the tool refuses the top third of the 13 prize scans unless you pass `--allow-reserved`. It knows a scan by its id or its shape, at any `--level`. **It does not know the second scans** (ids that start with `20261223`) that the prize page now lists for ten of these scrolls. The same physical region is reserved there, at other z positions: check that yourself.
- **Missing data:** it warns when part of a cube is all zeros.

## Speed modes

| `--speed` | What changes | Output |
|---|---|---|
| `original` | Nothing: the original code path, with its pauses | The reference. Values vary by about 0.0000003 between runs |
| `exact` (default) | No trips through the CPU, no fixed pauses, a fixed summing order | Byte for byte what `original` gives with a fixed summing order |
| `fast` | Also villa's fused normalisation kernels, which villa ships but leaves off | Same 27 windows, slightly different rounding. A few sheets change |
| `fastest` | Also 8 windows of 144 voxels instead of 27 of 128 | Different sheets in many cubes. No measurable change in accuracy on this benchmark |

![Ink on the two benchmark strips in four settings](modes.png)

Against `original`, over all 367 cubes:

| | `fast` | `fastest` | `fastest --readings 4` |
|---|---|---|---|
| Change in AUC on PHerc1447 | -0.000 (-0.000 to 0.000) | +0.001 (-0.003 to 0.004) | +0.002 (-0.008 to 0.013) |
| The same, without the cubes that touch the surface model's training data | -0.000 (-0.001 to -0.000) | +0.000 (-0.004 to 0.004) | -0.005 (-0.020 to 0.011) |
| Change in AUC on PHerc0841 | -0.001 (-0.002 to 0.000) | -0.000 (-0.007 to 0.006) | +0.010 (-0.003 to 0.024) |
| The same, without the cubes that touch the surface model's training data | -0.001 (-0.003 to 0.001) | -0.001 (-0.011 to 0.009) | +0.008 (-0.011 to 0.037) |
| Cubes with a different number of sheets | 85 of 367 | 252 of 367 | 252 of 367 |
| Correlation of the ink values, PHerc1447 / PHerc0841 | 0.998 / 0.992 | 0.976 / 0.918 | 0.925 / 0.892 |
| Sheet voxels found by both, as a share of those found by either, PHerc1447 / PHerc0841 | 99.8% / 98.0% | 94.9% / 82.9% | 94.9% / 82.9% |

The 95% intervals in this section and in the table at the top come from `benchmark/compare_modes.py`. It takes the surface points, labels, blending and AUC from the original `benchmark/benchmark.py`, which is unchanged, but resamples blocks of 256 pixels, about the size of a letter. The [results](#results) of the original README resample 64-pixel blocks, which makes their intervals narrower. No interval accounts for the small number of letters: about eight, on two scrolls.

So we measured no loss of accuracy with `fastest` on these strips, but its output is not the same. Use `exact` if you need to match earlier results.

- **Why the windows can grow:** the surface model scales its position code to the window size. `fastest` keeps the spacing the model was trained with, so a larger window looks like more of the same papyrus and not like a zoomed-out view.
- **Pauses:** the original sleeps 40 ms after every third window and 250 ms after every cube to protect the display driver of a shared GPU. Part of the gain of `exact` is leaving these out. If your display stutters, use `--speed original`.
- `fast` and `fastest` need CUDA, and villa's fused kernels need an RTX 30 card or later. On older cards the tool warns and uses plain kernels. `original` and `exact` also run on the CPU.
- **Background work:** in every mode except `original`, the tool reads the next cube and saves the last one while the GPU works. If the computer stops, you lose at most two cubes: the one being saved and the one being computed.
- One output folder holds one mode. The tool refuses to mix them.

**`--readings 4`** goes with any `--speed`. The ink reader then reads every tile four times: as it is, mirrored each way, and mirrored both ways. The tool keeps the mean. What we measured with `--speed fastest`:

- On one published line each of PHerc0343 and PHerc0306B, the ink agrees better with the official ink map: correlation 0.836 against 0.817 for one reading, and 0.851 against 0.836. The same ink reader made that map, on a mesh and without the cube limit. So this is agreement with another ink map, not a test of whether people can read more. The ink reader was trained on PHerc0343P, which the Vesuvius open data lists as a separate fragment with its own scans, and not on this scan of PHerc0343. We do not know whether the two once belonged to the same roll.
- Against the ink labels of the two strips, the gain is not clear, as the table shows.
- Over the whole PHerc0841 strip it took 6.0 seconds per cube, against 4.0 for one reading.

To compare the modes on the two benchmark strips yourself, see [Reproduce](#reproduce).

### Compiling

`--compile` goes with `--speed fastest`. PyTorch then compiles both models before it runs them.

| `--speed fastest` with | Seconds per cube: plain / compiled | Change in AUC, PHerc1447 | Change in AUC, PHerc0841 |
|---|---|---|---|
| cubes of 256 voxels, one reading | 3.0 / 2.5 | +0.000 (-0.000 to +0.001) | -0.001 (-0.003 to +0.001) |
| `--cube-size largest --readings 4` | 5.3 / 4.3 | +0.000 (-0.001 to +0.001) | -0.001 (-0.004 to +0.000) |

- **Use it for long runs.** The first cube takes about 10 seconds longer, which pays back after about 10 to 20 cubes. The very first time it takes about 30 to 40 seconds longer, because PyTorch then builds its compiled files and saves them in the temporary folder. That pays back after about 35 to 80 cubes.
- **Times:** medians over five cubes from each of four scrolls, on an RTX 3070, the only card we tried. They leave out the first cube. Both columns are the current version, which is faster than the older times in the other tables. Over the whole PHerc0841 strip, 219 cubes of 256 voxels, it took 2.9 seconds per cube instead of 3.5.
- **The output is not the same,** because compiled code rounds differently. With cubes of 256 voxels and one reading, 113 of the 367 cubes of the two strips get a different number of sheets than without `--compile`. The two runs share 99.2% (PHerc1447) and 96.8% (PHerc0841) of the sheet voxels that either finds, and the ink values correlate at 0.993 and 0.985. Most values move by less than 0.03, a few by up to 0.6, and in the worst cube the runs share 84% of the voxels.
- **On our computer it repeats while PyTorch's saved files are in place:** 12 cubes in both settings, computed again the next day, gave the same files bit for bit. When PyTorch builds those files again, tiny differences appear: on six cubes in both settings, no ink value moved by more than 0.002, and two of the 12 files gained or lost 12 and 7 sheet voxels out of 7 to 8 million. With another GPU or another version of PyTorch, expect more.
- PyTorch may print two hints at the start, about `set_float32_matmul_precision` and `max_autotune_gemm`. They are harmless.
- **Accuracy:** the AUCs use all 367 cubes and the human labels. We wrote down the limits before the runs: at most 0.005 lower, with an interval not wholly below zero. We did not score it on the two published lines.
- One output folder holds one setting, and the tool refuses to mix them. Continue a folder made with `--compile` with this version or a later one: older versions do not notice the difference.

The scores, differences and times are in [compile.json](benchmark/results/compile.json).

## Larger cubes

`--cube-size largest` reads the largest cube of a multiple of 8 voxels that fits in 2.5 mm: 288 voxels at 8.64 um and 264 at 9.366 um, instead of 256. It needs `--speed fastest` and an explicit `--voxel-um`. Cubes stay 128 voxels apart, so there are as many of them and they overlap more.

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python incrop_3d_ink.py \
    --volume /path/to/scan.zarr --voxel-um 8.64 --umbilicus umbilicus.json \
    --z-range 13568 14112 --box 2304 3104 2176 2976 --speed fastest --cube-size largest --readings 4 --out out/
```

| `--speed fastest` with | Line of PHerc0343 | Line of PHerc0306B | AUC PHerc1447 | AUC PHerc0841 | Seconds per cube: 8.64 um scans / PHerc0841 |
|---|---|---|---|---|---|
| 256 cubes, one reading | 0.817 | 0.836 | 0.812 | 0.858 | 3.3 / 3.7 |
| 256 cubes, `--readings 4` | 0.836 | 0.851 | 0.814 | 0.868 | 5.0 on other cubes, see the table at the top |
| `--cube-size largest` | 0.861 | 0.856 | 0.820 | 0.860 | 4.5 / 3.8 |
| `--cube-size largest --readings 4` | **0.877** | **0.868** | 0.821 | 0.870 | 6.1 / 6.3 |

![Two published lines: the published ink map, and the tool's ink with 256 cubes and with the largest cubes and four readings](larger_cubes.png)

The two lines, inside the boxes around their letters. Each row is scaled from the 5th to the 99.5th percentile of its own ink. The number is the correlation with the published map in the top row. The difference is small to the eye.

- **Lines:** correlation with the official ink map of one published line each. The same ink reader made that map, on a mesh and without the cube limit, so larger cubes are expected to match it better.
- **Reading: no gain shown.** In a small blind test, an AI model read the 22 letters of these two lines four times each. Of the 88 answers, 39 were right from the largest cubes with four readings, 41 from 256 cubes with one reading and 56 from the official map. The difference of -2 has a 95% interval from -11 to 8, so the test cannot show a small gain or loss.
- **On 34 other letters:** we also tried this setting on another part of PHerc0841, with letters from the data set [herculaneum-strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips) by GreenTomato5. The mean AUC rises from 0.833 to 0.843 (+0.010, 0.004 to 0.016). Those ink labels are mostly an ink model's prediction cut at a threshold, so this is not a check against ink marked by hand. An AI model read each letter twice: 30 of the 68 answers were right, against 28 for 256 cubes with one reading and 60 for the labels themselves. The numbers are in [other_tests.json](benchmark/results/other_tests.json).
- **AUC:** the two benchmark strips with human labels. Against 256 cubes with one reading, the change with the largest cubes and four readings is +0.008 (-0.001 to +0.019) on PHerc1447 and +0.012 (-0.007 to +0.034) on PHerc0841. So the labels show no loss, and no clear gain either.
- **How we chose:** six settings, with a rule written down before any result was opened. The rule picked the largest cubes with four readings. The two lines that picked it are the same lines as in the table, so expect less on other scrolls.
- **The gain belongs to the whole setting.** A larger cube shows the ink reader more of each letter, but it also overlaps its neighbours more, and the surface model sees larger windows.
- **Speed:** medians over five cubes from each of the four scrolls, on the same RTX 3070 with nothing else running. The largest cubes with four readings take a little less than half the time of the original tool at its own cube size.
- One output folder holds one cube size. The tool refuses to mix them.

All numbers except those of the 34 other letters are in [larger_cubes.json](benchmark/results/larger_cubes.json).

## Cover a z-range

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python incrop_3d_ink.py \
    --volume /path/to/scan.zarr --voxel-um 9.366 --umbilicus umbilicus.json \
    --z-range 13568 14080 --box 2304 3072 2176 2944 --speed fastest --out out/
```

This example is a block of 512 x 768 x 768 voxels, 75 cubes. Without `--box`, the command covers whole slices. For a slice of 7,700 x 7,700 voxels, this z-range is 10,800 cubes: about 10 to 12 hours on an RTX 3070 and up to 270 GB of cube files at a time (180 GB with `--speed original`). Cubes without papyrus lower both. We have tested the command on a block of 12 cubes, not on whole slices.

- Cubes are spaced 128 voxels apart, and the last one ends exactly at the end of the range. `--box Y0 Y1 X0 X1` covers only part of each slice.
- Cubes that are all zeros are skipped. For cubes that are partly zero, it reports how many there were at the end: masked papyrus, or chunks missing on disk.
- `out/ink.zarr` grows while the run goes on. Cube files (about 25 MB each, and 36 MB for cubes of 288) are deleted once no later cube needs them, so the disk holds three or four layers of cubes (two or three with `--speed original`). The tool prints the expected peak at the start. `--keep-cubes` keeps them all.
- To continue after a crash, run the same command again.
- **With `--method lift`, ask for 128 voxels more on each side than you need.** It does not reach the corners of a cube, so the outer part of the range has gaps, which are 0 in the output. Neighbouring z-ranges need this overlap too.
- **`--umbilicus` is required.** Every cube is read on its own, so a centre that this tool estimated from several cubes is refused. The file is either `{"centre_yx": [y, x]}`, in voxels of the level being read, or villa's format, `{"control_points": [{"z": 0, "y": 3500, "x": 3500}, ...]}`, in level-0 voxels and interpolated between points. The Vesuvius Challenge publishes such files for some scans, but we found none for six of the 13 scans of the 3D Ink prize. For those six, Alexey Drobkov has published [centres placed by hand](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici) (MIT). Read that project's warnings first: PHerc1218 is off by up to about 7 mm between z 7500 and 9500, and PHerc0268 has two centres side by side for part of its height. We tried only the file for PHerc1447.

## Running without a GPU

The tool needs an NVIDIA GPU by default, but `--device cpu` runs it on the CPU. `--device` accepts `auto` (the default: CUDA if available, otherwise the CPU), `cuda` or `cpu`. With `auto` on a machine that has CUDA, or with `--device cuda`, it behaves exactly as before. CPU results are close to GPU results but not identical, because the CPU runs the models in float32 and CUDA uses mixed precision. On one PHerc1447 test cube the ink values had a correlation of 0.996, and 0.3% of sheet voxels were present in only one of the two results.

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python incrop_3d_ink.py \
    --volume /path/to/scan.zarr --voxel-um 9.366 \
    --origin 13824 2432 2304 --out out/ --device cpu
```

What to expect of the default method on a CPU, from a test on an 8-core Linux machine with 16 GB of RAM (CPU builds of torch and torchvision, villa `f182f60`):

- Each 256^3 cube took about 6-16 minutes, against about 10.9 s per cube on a laptop RTX 5070 Ti. The machine was shared with other jobs, so wall times varied.
- Peak memory was about 4.1-4.2 GB of RAM.
- About 85-90% of the time goes to the surface step (atlas-mini-h). The reader takes about 35-60 s per cube.
- On one cube with known ink, scoring against the organisers' labels gave AUC 0.863, in line with the 0.86 reported above for the PHerc0841 strip. That is one cube only.

Install tip: install the CPU builds of torch and torchvision together, for example with `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`. A CUDA build of torchvision next to CPU torch fails with `operator torchvision::nms does not exist`.

## How it works

1. **Surface:** [atlas-mini-h-allowed](https://github.com/AlexanderSychev2005/atlas-mini-h-allowed) predicts the recto surface and its direction in 27 overlapping windows.
2. **Centre:** lines along the predicted surface normals are intersected by least squares. On these strips at most 0.6% of mesh normals then pointed the wrong way.
3. **Sheets:** surface peaks are joined to neighbours only where the height fits the local slope. A sheet has one height per column, so touching sheets stay apart.
4. **Read:** 17 layers around each sheet go to [reader-v3](https://github.com/DomRusso2/reader-v3). Layers outside the cube are zero.
5. **Write back:** ink goes onto a thin slab on the recto side, so it does not bleed onto the next sheet.

`--method lift` replaces all of these steps: see [Yupeng Tang's method](#yupeng-tangs-method---method-lift).

The original settings were fixed before any score was seen. Surface windows run one at a time: batching them was about 13% faster but changed some ink values by up to 0.76.

## Reproduce

```bash
RUN="uv run --project $VILLA_DIR/vesuvius --extra models python"
$RUN benchmark/fetch_data.py --data data/     # public files, 2.5 GB
$RUN incrop_3d_ink.py --volume data/p1447/ct.zarr --volume-id 20250521151220 \
    --origins benchmark/origins_PHerc1447.json --out runs/PHerc1447
$RUN incrop_3d_ink.py --volume data/p0841/ct.zarr --volume-id 20250821151531 --voxel-um 9.366 \
    --origins benchmark/origins_PHerc0841.json --out runs/PHerc0841
$RUN benchmark/benchmark.py --data data/ --runs runs/ --villa "$VILLA_DIR"
$RUN benchmark/figure.py --runs runs/
```

These commands now use `--speed exact`. To compare modes, run the two strips once per mode into `runs/<mode>/`, then:

```bash
$RUN benchmark/compare_modes.py --data data/ --out modes.json --figure modes.png \
    --run original=runs/original --run fast=runs/fast --run fastest=runs/fastest     # about 20 minutes, no GPU
$RUN tests/test_fast.py     # no GPU, weights or data needed; about 2 minutes
```

With `--speed original`, the two runs take about 70 minutes on a laptop RTX 5070 Ti.

The PHerc1447 result was made with this tool. The PHerc0841 cubes came from the research version of the same code; three of them were recomputed with this script and agree to within 0.0000002.

## Credits and licence

This code is MIT (see [LICENSE](LICENSE)). The original tool is by Jamie McAllister. `--method lift` is by Yupeng Tang: `ink3d_lift.py` is a copy from [vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) with small changes (MIT). The speed modes use fused kernels from villa and port the normalisation of villa's `vc_reader`, and `--readings 4` calls villa's mirror averaging (all MIT; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). It relies on villa, stos and DINOvol (Vesuvius Challenge), reader-v3 (Domenico Russo), atlas-mini-h (Samir Lerognon) and its allowed-data version (Alexander Sychev), Lift9 (Andre Burnt), and the [PHerc1447 surfaces and labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) by YoussefMoNader. Those labels are CC BY-NC 4.0: they are used for scoring and appear in `dec31_summary_figure.png` and `modes.png`, which are therefore not covered by the MIT licence. No third-party weights or data are included here. The DINOvol checkpoint states no licence, and the CT scans have their own terms.
