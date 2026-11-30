# t4-diffusion

Run Stable Diffusion on a free Google Colab T4 GPU without it running out of memory.

Stable Diffusion normally needs a lot of GPU memory and a lot of time. Colab gives
you a T4 for free, but that T4 is small and slow. This package makes Stable
Diffusion fit on it.

You write the same code you would write with HuggingFace `diffusers`. Nothing else
changes.

```python
from diffusion_trt import OptimizedPipeline, PipelineConfig

config = PipelineConfig(model_id="stabilityai/sdxl-turbo")
pipeline = OptimizedPipeline.from_pretrained(config.model_id, config=config)

image = pipeline("A photo of a cat wearing sunglasses")[0]
image.save("output.png")
```

## What problem does this solve?

A free Colab session gives you two limits:

- **15.6 GB of GPU memory** (this is called VRAM)
- **about 12 GB of regular computer memory** (this is called host RAM)

Plain Stable Diffusion is too big for both. SDXL-Turbo takes around 7-8 GB of
host RAM just to load, and SD 1.5 runs 20 slow steps that have to finish before
you get your picture.

This package does three things to fix that:

1. **Shrinks the model** by storing its numbers in a smaller format (INT8 instead
   of FP16). The weights take about half the space, so more fits in memory.
2. **Skips work that isn't needed** by reusing results from earlier steps.
3. **Watches the memory** while it runs, so you get a clear error instead of the
   Colab session dying with no explanation.

## How it works

### Step 1: Load the model

The model is downloaded from HuggingFace and loaded in half precision (FP16).
Right after loading, this package turns on two things that `diffusers` also
supports but doesn't enable by default:

- **Attention slicing** — splits a big attention operation into smaller pieces,
  so it needs less memory to run
- **VAE tiling** — decodes the image in tiles instead of all at once, which
  saves a lot of memory at the end of generation

Then it checks how much VRAM was used. If the model doesn't fit in 15.6 GB, you
get an error that says so, instead of a crash later.

### Step 2: Make the numbers smaller (INT8)

A model's weights are just a huge pile of decimal numbers. FP16 stores each one
in 16 bits, INT8 stores each one in 8 bits. That's half the space for each
number.

Cutting them in half loses a little precision. To keep quality in check, the
package feeds the model a set of example prompts first, watches what values the
layers produce, and uses that to pick sensible rounding values for each layer.
Some layers that are known to be sensitive (like the input and output
convolutions) are left alone in FP16.

It also compares the quantized model's output against the original and reports
how far apart they are. If the difference is too big, it tells you which layers
are the problem.

There are two ways to do this, and they trade speed against memory:

| | `quanto` (default) | `tensorrt` (opt-in) |
|---|---|---|
| What it does | Rewrites the weights in place | Exports to ONNX, then builds a compiled TensorRT engine |
| Extra computer RAM needed | Almost none | **4 GB or more** during the export step |
| Works on free Colab? | Yes | Usually crashes the session |
| Speed on our test GPU (RTX 5080) | 0.86x — slower than plain FP16 | 1.95x — about twice as fast |
| Use it when | You're on free Colab, or RAM is tight | You have 16 GB+ of RAM and want speed |

**Why `quanto` is the default:** it never does the ONNX export, and that export
is the step that eats 4 GB of RAM and kills free Colab sessions. `quanto` just
changes the weights and moves on.

**Honest warning:** on the GPU we tested, `quanto` made things *slower*, not
faster (0.86x). It still saves memory (1.91 GB vs 2.64 GB), and it's the only
option that reliably runs on free Colab. If you want a real speedup, use
`tensorrt`.

To pick the other one, set the backend explicitly:

```python
config = PipelineConfig(model_id="stabilityai/sdxl-turbo", backend="tensorrt")
```

### Step 3: Reuse results instead of recomputing them (feature caching)

Here's the idea. A diffusion model turns noise into a picture over many steps.
Early on, the steps are doing something like "decide the rough layout". Later
steps are doing "add fine detail". The early part of the process doesn't
change much between two adjacent steps.

So: fully compute the model on some steps, and on the steps in between, reuse
the features from the last full step instead of recalculating them.

```python
config = PipelineConfig(
    model_id="stabilityai/sdxl-turbo",
    enable_caching=True,
    cache_interval=3,   # fully compute every 3rd step, reuse in between
)
```

With `cache_interval=3`, roughly two out of every three steps skip most of the
work.

The cache is kept in memory and is limited to 2 GB by default. When it gets too
big, the oldest entries are dropped. You can change the limit with
`max_cache_size_gb`.

### Step 4: Run it

Calling the pipeline works like any other `diffusers` pipeline:

```python
images = pipeline(
    "A photo of a cat wearing sunglasses",
    negative_prompt="blurry, low quality",
    num_inference_steps=4,
    guidance_scale=0.0,
    seed=42,            # same seed = same image, every time
)
```

Before, during, and after generation, the package checks memory usage. If it
gets close to the limit, it clears the cache to free memory up. If it goes over,
you get an error explaining what happened.

### The whole flow

```
from_pretrained()
   │
   ├─ 1. Download and load the model (FP16)
   │      └─ Turn on attention slicing + VAE tiling
   │      └─ Check VRAM usage
   │
   ├─ 2. Shrink to INT8
   │      ├─ Make calibration data from example prompts
   │      ├─ Quantize the weights (skip sensitive layers)
   │      └─ Compare output to the original and report the difference
   │
   └─ 3. Set up the feature cache

__call__("your prompt")
   │
   └─ For each step:
         ├─ Full step?   → compute everything, save the result
         └─ Skip step?   → reuse the saved result
```

## Presets

If you don't want to pick settings yourself, use a preset. Each one is a
model plus a resolution plus sensible step and guidance values.

```python
from diffusion_trt import get_preset, list_presets, get_recommended_preset

print(list_presets())                       # see all of them

config = get_preset("SDXL_TURBO_512")       # pick one by name
config = get_recommended_preset()           # or let it pick based on your VRAM
```

| Preset | Model | Size | Steps |
|---|---|---|---|
| `SD15_512` | SD 1.5 | 512×512 | 20 |
| `SD15_768` | SD 1.5 | 768×768 | 20 |
| `SDXL_TURBO_512` | SDXL-Turbo | 512×512 | 4 |
| `SDXL_768` | SDXL-Turbo | 768×768 | 4 |
| `SDXL_1024` | SDXL-Turbo | 1024×1024 | 4 |

`SDXL_1024` uses about 14 GB, which is close to the 15.6 GB limit. It works,
but it's tight — use 512×512 or 768×768 if you want to be safe.

## Supported models

- **SDXL-Turbo** (`stabilityai/sdxl-turbo`) — 4 steps, fastest
- **Stable Diffusion 1.5** (`runwayml/stable-diffusion-v1-5`) — 20 steps, better quality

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
memory, but it doesn't make things faster on that GPU — most likely because
that GPU has no fast INT8 math for this kind of quantization, so it pays for
converting back to full precision without getting a compute speedup in return.

We haven't re-run the `tensorrt` backend on an actual T4, because it needs more
computer RAM than free Colab provides. Its RAM usage is understood, and it
builds reliably on any machine with enough RAM to spare.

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

There's also an automatic cache. The first build for a given model, resolution,
and setup gets saved to `~/.cache/diffusion_trt/engines/`. Run it again with the
same settings and it loads the cached engine in a couple of seconds. You can
move the folder with the `DIFFUSION_TRT_ENGINE_CACHE_DIR` environment variable.

This only works on the same machine. TensorRT engines are tied to the GPU
architecture and TensorRT version they were built with, so an engine built on
one machine won't load on another.

## Checking if you have enough RAM for the TensorRT backend

Worth running before you try it:

```python
from diffusion_trt import OptimizedPipeline

check = OptimizedPipeline.estimate_tensorrt_build_requirements()
print(check["message"])
```

It won't catch every out-of-memory error (other programs can take RAM while
your build is running), but it catches the obvious case instead of letting your
session die silently.

## What each option does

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
- More than the ~12 GB of computer RAM that free Colab gives you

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
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, how the tests are laid out,
and what's wanted next. [ROADMAP.md](ROADMAP.md) has the plan for upcoming
versions.

## License

MIT License
