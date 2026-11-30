# t4-diffusion

Run Stable Diffusion on a free Google Colab T4 GPU without it running out of memory.

Stable Diffusion is built for big, fast GPUs. A free Colab session gives you a
T4, which is a small and slow GPU with 15.6 GB of memory. Most Stable Diffusion
setups don't fit there, and the ones that do are painfully slow.

This package makes Stable Diffusion fit on a free T4, and gives you a choice of
two ways to speed it up.

You write the same code you would write with HuggingFace `diffusers`. Nothing
else changes.

```python

from diffusion_trt import OptimizedPipeline, PipelineConfig

config = PipelineConfig(model_id="stabilityai/sdxl-turbo")
pipeline = OptimizedPipeline.from_pretrained(config.model_id, config=config)

image = pipeline("A photo of a cat wearing sunglasses")[0]
image.save("output.png")
```

> **A note on the examples here:** there are no sample images in this repo.
> This is an infrastructure project that uses image generation as its
> workload, so the interesting output is the measurements — how much memory it
> uses, how long it takes, how many steps get skipped — not the pictures. See
> [How to verify it works](#how-to-verify-it-works) for a script that runs the
> whole thing and prints the results as plain text.

---

## Table of contents

- [What this project is](#what-this-project-is)
- [The problem it solves](#the-problem-it-solves)
- [How it works](#how-it-works)
  - [Step 1 — Loading the model](#step-1--loading-the-model)
  - [Step 2 — Shrinking the model to INT8](#step-2--shrinking-the-model-to-int8)
  - [Step 3 — Caching features between steps](#step-3--caching-features-between-steps)
  - [Step 4 — Generating an image](#step-4--generating-an-image)
- [The two backends](#the-two-backends)
- [The whole flow, in one picture](#the-whole-flow-in-one-picture)
- [Speed and memory numbers](#speed-and-memory-numbers)
- [How to verify it works](#how-to-verify-it-works)
- [Supported models](#supported-models)
- [Presets](#presets)
- [Saving an engine so you don't rebuild it](#saving-an-engine-so-you-dont-rebuild-it)
- [Checking if you have enough RAM](#checking-if-you-have-enough-ram)
- [Configuration options](#configuration-options)
- [Installation](#installation)
- [Notebooks](#notebooks)
- [Requirements](#requirements)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)
- [License](#license)

---

## What this project is

A Python package that wraps a Stable Diffusion model so it can run inside the
memory limits of a free Colab T4, while trying to make it as fast as possible.

It does three things, all of them optional and all of them automatic once you
call `from_pretrained()`:

| Technique | What it does | Why it helps |
|---|---|---|
| **INT8 quantization** | Stores the model's weights using half the memory | The model fits in VRAM that it otherwise wouldn't |
| **Feature caching** | Reuses results from earlier steps instead of recomputing them | Fewer steps to actually compute |
| **VRAM monitoring** | Watches memory while it runs and cleans up when it gets close | You get a real error message instead of a dead session |

It's built around three ideas that come from reading about how people run
diffusion models on small GPUs:

1. **The model is usually bigger than it needs to be.** Stable Diffusion weights
   are stored in FP16, which keeps every number in 16 bits. Most of that
   precision is wasted. INT8 keeps each number in 8 bits, halving the memory,
   with a small and measurable drop in quality.

2. **Most steps don't need full work.** A diffusion model starts with noise and
   slowly turns it into a picture. Early steps decide the rough shapes; later
   steps add detail. The early part barely changes between two neighbouring
   steps, so some of it can be reused.

3. **Free Colab fails silently.** When a session runs out of memory, Colab
   kills the kernel and you get no traceback, no error, just a dead notebook.
   Most of the time this project is the difference between getting a picture and
   getting a blank screen.

## The problem it solves

A free Colab session gives you two limits, and people usually only think about
the first one:

| | What it is | Limit |
|---|---|---|
| **VRAM** | Memory on the GPU itself | 15.6 GB |
| **Host RAM** | Ordinary computer memory | about 12 GB |

The host RAM limit is the one that catches people out. Loading SDXL-Turbo
already takes around 7-8 GB of it. Then certain optimization steps need extra
memory on top of that, and the session dies.

The GPU side has its own problem. SDXL at 1024×1024 with everything switched on
gets very close to the 15.6 GB ceiling, which means you're one step away from
failure.

And then there's speed. SD 1.5 needs 20 steps. On a T4, each step is slow.
Being able to run in 4 steps instead of 20 (using SDXL-Turbo) or skipping work
between steps is the difference between a usable tool and an unusable one.

## How it works

### Step 1 — Loading the model

The model comes down from HuggingFace and is loaded in half precision (FP16).

The moment it lands in memory, this package turns on two things that
`diffusers` supports but leaves off by default:

- **Attention slicing** — the attention layer normally computes against the
  whole image at once, which needs a big chunk of memory in one go. Slicing
  splits it into smaller pieces and runs them one at a time. Less memory used,
  slightly slower.
- **VAE tiling** — the VAE decodes the final latent back into a picture, and
  doing that for a 1024×1024 image in one piece is memory-hungry. Tiling does
  it in sections instead.

Then it checks how much VRAM the load actually used. If the model doesn't fit
inside 15.6 GB, you get an error that says so and tells you to free memory or
pick a smaller model — not a crash twenty minutes later.

Downloads are retried up to three times with a growing wait between attempts,
because a half-finished download of a 7 GB model over a flaky connection is
common enough to be worth handling.

### Step 2 — Shrinking the model to INT8

**What INT8 means.** A model's weights are just a huge pile of numbers. FP16
stores each one in 16 bits; INT8 stores each one in 8 bits. Half the memory
for every single weight, so the whole model shrinks to roughly half its size.

**Why it doesn't destroy the image.** Cutting precision in half does lose
something. To keep it from mattering, the model isn't just rounded blindly:

1. **Calibration.** Before shrinking anything, the package runs a set of
   example prompts through the model and watches what values each layer
   produces. It needs different prompts for different setups — the built-in set
   covers portraits, landscapes, architecture, animals, and abstract subjects, so
   the ranges aren't skewed toward one kind of image.

2. **Smoothing.** Some layers have a few values that are far bigger than the
   rest. When those get squeezed into 8 bits, they eat the available range and
   everything else turns to mush. SmoothQuant moves a little of that range into
   the weights before rounding, so the awkward values stop dominating.

3. **Leaving sensitive layers alone.** Some layers genuinely break when shrunk.
   The time embedding, the input and output convolutions, and the skip
   connections are kept in FP16. They're a small fraction of the model, so
   keeping them full-size costs little memory and avoids visible damage.

4. **Checking the result.** After shrinking, the package runs both versions on
   the same input and measures how different the outputs are. If the difference
   is too large, it reports which layers are responsible so you can exclude
   them.

There's a knob for the last part: `exclude_layers` lets you name layers to keep
in FP16. And `num_calibration_samples` controls how many examples get used —
more examples means better ranges, at the cost of more time.

### Step 3 — Caching features between steps

**The idea.** A diffusion model starts with random noise and removes it over
many steps until a picture appears. Early on, the steps are doing something
like "decide the rough layout and the main shapes". Later, they're doing
"add the fine texture and edges". The early part of the process changes very
little between two adjacent steps.

**The trick.** So the package fully computes the model on some steps, and on
the steps in between, it reuses the features from the last full step instead of
recomputing them.

```python
config = PipelineConfig(
    model_id="stabilityai/sdxl-turbo",
    enable_caching=True,
    cache_interval=3,   # fully compute every 3rd step, reuse in between
)
```

With `cache_interval=3`, roughly two out of every three steps skip most of the
work. With `cache_interval=2`, it's one in two. Setting it to `1` disables the
skipping entirely and every step is computed fresh.

**The limits.** Cached features are held in VRAM, so the cache has a size
ceiling — 2 GB by default, which is the most that fits on a T4 without
crowding out the model. When it fills up, the oldest entries get dropped. The
cache is cleared between separate generations, since features from one prompt
are useless for another.

### Step 4 — Generating an image

Calling the pipeline works exactly like any other `diffusers` pipeline:

```python
images = pipeline(
    "A photo of a cat wearing sunglasses",
    negative_prompt="blurry, low quality",
    num_inference_steps=4,
    guidance_scale=0.0,
    seed=42,            # same seed = same image, every time
)
```

Before, during, and after generation, memory is checked. When usage gets close
to the limit, the cache is cleared to free space up. If it goes over, you get
an error that says what happened and how much was in use.

## The two backends

Shrinking a model to INT8 can be done two ways, and they trade speed against
memory use.

| | `quanto` (default) | `tensorrt` (opt-in) |
|---|---|---|
| **What it does** | Rewrites the weights in place | Exports to ONNX, then builds a compiled TensorRT engine |
| **Extra host RAM needed** | Almost none | **4 GB or more** during the export step alone |
| **Works on free Colab?** | Yes | Usually kills the session |
| **Speed on our test GPU (RTX 5080)** | 0.86x — slower than plain FP16 | 1.95x — about twice as fast |
| **Peak VRAM (RTX 5080, SD 1.5)** | 1.91 GB | 1.03 GB |
| **Use it when** | You're on free Colab, or RAM is tight | You have 16 GB+ of RAM and want speed |

**Why `quanto` is the default.** It never does the ONNX export, and that export
is exactly the step that eats 4 GB of RAM and kills free Colab sessions.
`quanto` just changes the weights and moves on, so it runs where the other one
can't.

**Honest warning about speed.** On the GPU we measured, `quanto` made things
*slower*, not faster (0.86x — 1100 ms against a 947 ms baseline). It still
saves memory (1.91 GB against 2.64 GB), and it's the only option that reliably
runs on free Colab, but don't expect it to be a speed win on its own. The
likely reason is that this GPU has no fast INT8 math for this kind of
quantization, so it pays to convert back to full precision without getting a
compute speedup in return.

**Why `tensorrt` is worth opting into.** It measured 1.95x faster than FP16
(486 ms against 947 ms) on the same GPU, using real INT8 tensor-core kernels
from a compiled engine. If you have RAM to spare — Colab Pro's higher-RAM
runtimes, your own GPU, a cloud GPU box — it's the better choice.

To pick it, set the backend explicitly:

```python
config = PipelineConfig(model_id="stabilityai/sdxl-turbo", backend="tensorrt")
```

## The whole flow, in one picture

```
from_pretrained()
   │
   ├─ 1. Download and load the model (FP16)
   │      ├─ Turn on attention slicing + VAE tiling
   │      ├─ Check VRAM usage, error if it doesn't fit
   │      └─ Retry the download up to 3 times if it fails
   │
   ├─ 2. Shrink to INT8
   │      ├─ Run example prompts through the model (calibration)
   │      ├─ Smooth out the layers with awkward value ranges
   │      ├─ Quantize the weights, skipping sensitive layers
   │      └─ Compare against the original and report the difference
   │
   ├─ 3. Set up the feature cache (2 GB limit)
   │
   └─ 4. Ready to generate


__call__("your prompt")
   │
   ├─ Check VRAM, clear the cache if it's getting close
   │
   └─ For each step:
         ├─ Full step?  → compute everything, save the features
         └─ Skip step?  → reuse the saved features
   │
   └─ Check VRAM again
```

## Speed and memory numbers

Measured on a real free-tier Colab T4 (SDXL-Turbo, 4 steps, 512×512):

| | |
|---|---|
| Peak VRAM while loading | 6.62 GB |
| Peak VRAM while generating | 5.16 GB |
| Time per image | 2158 ms |
| Images per second | 0.46 - 0.51 |
| VRAM left over | 11.34 GB of 15.6 GB |

Measured on a local RTX 5080 (SD 1.5, 20 steps, 512×512):

| Backend | Time per image | Images/sec | Peak VRAM | vs FP16 |
|---|---|---|---|---|
| FP16 (no shrinking) | 947 ms | 1.06 | 2.64 GB | baseline |
| `quanto` | 1100 ms | 0.91 | 1.91 GB | 0.86x (slower) |
| `tensorrt` | 486 ms | 2.06 | 1.03 GB | 1.95x |

The 5080 numbers look better than the T4 ones simply because a 5080 is a much
stronger GPU. That's expected.

The surprising part is `quanto` being slower than doing nothing. It saves
memory, but on that GPU it doesn't make things faster — most likely because
there's no fast INT8 math for this kind of quantization, so it pays for
converting back to full precision without getting a compute speedup in return.

We haven't re-run the `tensorrt` backend on an actual T4, because it needs more
host RAM than free Colab provides. Its RAM usage is understood, and it builds
reliably on any machine with enough RAM to spare.

You can reproduce these numbers yourself with `benchmarks/t4_benchmark_suite.py`.

## How to verify it works

If you want to see it run rather than take the tables on trust, there are three
ways, in increasing order of effort.

### The quick check

This runs the whole pipeline and prints what happened as plain text. No image
is saved — it generates them, measures them, and throws them away on purpose.

```bash
python examples/verification_run.py
```

```
CHECK 1 - Model loads, shrinks to INT8, and fits in memory
Load time            : 48.2 s
VRAM after load      : 6.62 GB
Limit                : 15.60 GB
Headroom left        : 8.98 GB
Result: PASS - model fits in the T4 budget

CHECK 3 - Same seed gives the same result (reproducibility)
Byte-for-byte same   : True
Result: PASS - outputs are reproducible

CHECK 4 - Feature cache is skipping work
Cache hits           : 6
Cache misses         : 2
Hit rate             : 75.0%
Result: PASS - the cache is being used

SUMMARY
  [PASS] Model loads and fits in the T4 budget
  [PASS] Generates an image
  [PASS] Same seed gives the same image
  [PASS] Feature cache skips work
  [PASS] Benchmark runs and stays in budget
```

The shape of the output is what matters here — the exact timings will differ
on your machine. Run it yourself to get real numbers for whatever GPU you
have.

### The test suite

504 tests. Most of them don't need a GPU.

```bash
pytest tests/unit -q                   # fast, no GPU needed
pytest tests/property -q               # Hypothesis invariant checks
pytest -m "not slow and not gpu" -q    # skip the slow and GPU-only ones
```

The property-based ones are the interesting ones. They check rules that should
hold for *any* input — that VRAM accounting never goes over budget, that the
cache never hands back a stale entry, that quantization error stays under the
threshold. Those are the bugs that hide in edge cases.

### The full benchmark

```bash
python benchmarks/t4_benchmark_suite.py
```

This prints a summary and writes two files: `benchmark_results.json` with the
raw numbers and `BENCHMARK_REPORT.md` with a formatted report. Run it on a real
T4 and the report is a ready-made results table.

### Presenting this project

If you need to show this to someone, [docs/PRESENTATION.md](docs/PRESENTATION.md)
has the details: what order to present things in, which numbers to lead with,
how to answer the hard questions, and what to leave out.

## Supported models

- **SDXL-Turbo** (`stabilityai/sdxl-turbo`) — 4 steps, fastest
- **Stable Diffusion 1.5** (`runwayml/stable-diffusion-v1-5`) — 20 steps, better quality

## Presets

If you don't want to pick settings yourself, use a preset. Each one is a model
plus a resolution plus sensible step and guidance values.

```python
from diffusion_trt import get_preset, list_presets, get_recommended_preset

print(list_presets())                       # see all of them

config = get_preset("SDXL_TURBO_512")       # pick one by name
config = get_recommended_preset()           # or let it pick based on your VRAM
```

| Preset | Model | Size | Steps | Guidance | Est. VRAM |
|---|---|---|---|---|---|
| `SD15_512` | SD 1.5 | 512×512 | 20 | 7.5 | 6.0 GB |
| `SD15_768` | SD 1.5 | 768×768 | 20 | 7.5 | 8.5 GB |
| `SDXL_TURBO_512` | SDXL-Turbo | 512×512 | 4 | 0.0 | 8.0 GB |
| `SDXL_768` | SDXL-Turbo | 768×768 | 4 | 0.0 | 10.5 GB |
| `SDXL_1024` | SDXL-Turbo | 1024×1024 | 4 | 0.0 | 14.0 GB |

`SDXL_1024` uses about 14 GB, which is close to the 15.6 GB limit. It works,
but it's tight — use 512×512 or 768×768 if you want to be safe.

`get_recommended_preset()` keeps a 2 GB safety margin, so asking it for a
12 GB budget will suggest `SDXL_768` rather than `SDXL_1024`.

## Saving an engine so you don't rebuild it

Building a TensorRT engine takes 1-2 minutes. You don't want to do that every
time you start a notebook.

```python
pipeline = OptimizedPipeline.from_pretrained(config.model_id, config=config)
pipeline.save_engine("my_engine.engine")
```

Later, load it back instead of rebuilding:

```python
pipeline = OptimizedPipeline.load_engine("my_engine.engine")
```

When you load an engine back, it checks that the engine was built with a
compatible TensorRT version and GPU before using it, so you get a clear error
rather than a crash if something doesn't match.

There's also an automatic cache. The first build for a given model, resolution,
and setup gets saved to `~/.cache/diffusion_trt/engines/`. Run it again with the
same settings and it loads the cached engine in a couple of seconds. You can
move the folder with the `DIFFUSION_TRT_ENGINE_CACHE_DIR` environment
variable.

This only works on the same machine. TensorRT engines are tied to the GPU
architecture and TensorRT version they were built with, so an engine built on
one machine won't load on another.

## Checking if you have enough RAM

Worth running before you try the `tensorrt` backend:

```python
from diffusion_trt import OptimizedPipeline

check = OptimizedPipeline.estimate_tensorrt_build_requirements()
print(check["message"])
```

It won't catch every out-of-memory error (other programs can take RAM while
your build is running), but it catches the obvious case instead of letting your
session die silently.

## Configuration options

| Option | Default | What it does |
|---|---|---|
| `model_id` | required | Which model to load |
| `enable_int8` | `True` | Shrink the model to INT8 |
| `backend` | `"quanto"` | `"quanto"` or `"tensorrt"` |
| `enable_caching` | `True` | Reuse features between steps |
| `cache_interval` | `3` | Fully compute every Nth step |
| `num_inference_steps` | `4` | How many steps to generate |
| `guidance_scale` | `0.0` | How closely to follow the prompt (0 for Turbo) |
| `seed` | `None` | Set it for reproducible images |
| `image_size` | `(512, 512)` | Output size |
| `max_cache_size_gb` | `2.0` | Memory the feature cache may use (max 2.0) |
| `exclude_layers` | `None` | Layers to keep in FP16 |
| `num_calibration_samples` | `32` | How many examples to use when shrinking |
| `optimization_level` | `3` | TensorRT build effort, 0-5 |

A few notes on the ones that aren't obvious:

- **`guidance_scale`** controls how literally the model follows your prompt.
  SDXL-Turbo is trained without guidance, so it wants `0.0`. SD 1.5 wants
  around `7.5`. Setting a high value on Turbo will give you worse images, not
  better ones.
- **`cache_interval=1`** turns off the skipping, so every step is computed
  fresh. That's the setting to use when you want to measure the raw model
  speed with no caching involved.
- **`max_cache_size_gb`** can't go above 2.0. It's rejected at startup rather
  than quietly eating into the memory the model needs.
- **`exclude_layers`** takes name patterns like `"conv_in"`. The layers that
  are already excluded by default don't need to be listed.

## Installation

### On Google Colab (free tier)

```bash
pip install git+https://github.com/Kishan0703/diffusion_inference_pipeline.git
```

That's it. The `quanto` backend is the default and needs nothing extra.

### On Colab Pro or your own GPU (for the `tensorrt` backend)

```bash
pip install "git+https://github.com/Kishan0703/diffusion_inference_pipeline.git#egg=diffusion-trt[tensorrt]"

pip install tensorrt tensorrt-lean onnx onnxscript
```

**Don't pin `torch` or `torchvision` on Colab.** The installed versions change
between sessions, and pinning them causes errors like
`torchvision::nms does not exist`. Pinning `transformers<4.46` and
`diffusers<0.31` is fine and recommended for `nvidia-modelopt`.

### On your own computer

```bash
git clone https://github.com/Kishan0703/diffusion_inference_pipeline.git
cd diffusion_inference_pipeline

pip install -e ".[dev]"          # quanto backend (default)
pip install -e ".[dev,tensorrt]" # + the tensorrt backend
```

## Notebooks

The Colab notebooks aren't tracked in this repo, because they carry output and
session state. Use
[`examples/colab_quickstart.py`](examples/colab_quickstart.py) instead — it
walks through the same steps one cell at a time.

## Requirements

- Python 3.10 or newer
- A CUDA GPU with compute capability 7.5 or better (T4, RTX 20xx+)
- PyTorch 2.1.0 or newer
- `optimum-quanto` 0.2.0 or newer (installed automatically)

Only for the `tensorrt` backend:

- `tensorrt` / `tensorrt-lean`
- `onnx`, `onnxscript`
- `nvidia-modelopt` 0.15.0+ (CUDA 12.x) or 0.39.0+ (CUDA 13.x)
- More than the ~12 GB of host RAM that free Colab gives you

## Project layout

```
diffusion_trt/
  pipeline.py       the OptimizedPipeline - ties everything together
  model_loader.py   downloads and loads the model
  quantizer.py      shrinks weights to INT8
  calibration.py    makes the example data used for shrinking
  cache_manager.py  saves and reuses features between steps
  trt_builder.py    builds and saves TensorRT engines
  presets.py        ready-made settings
  models.py         the data classes used everywhere
  utils/
    vram_monitor.py watches memory usage

tests/              unit, property and integration tests
examples/           runnable examples
benchmarks/         the benchmark suite
scripts/            standalone test scripts
docs/               presentation notes and guides
```

## Roadmap

[ROADMAP.md](ROADMAP.md) has the full plan. In short: LCM-LoRA support is
next, then SDXL-Lightning and Hyper-SD — all of them fast models that would
work well with this package.

## License

MIT License
