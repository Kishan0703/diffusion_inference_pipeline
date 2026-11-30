# How to present this project

This project generates images, but **it is not an image project**. It is an
infrastructure project that happens to use images as its workload.

That distinction matters, because it changes what you show people.

## The rule

Don't lead with pictures. Lead with **evidence that the thing works**.

A reviewer who sees a cat in sunglasses thinks "nice picture". A reviewer who
sees "the model loads in 6.6 GB, generates in 2158 ms, skips 2 of every 3 steps
via the cache, and stays reproducible across runs" thinks "this person knows
what they built".

The second one is harder to get and much more convincing.

---

## What to show, in order

### 1. The problem, in one sentence

> Free Colab gives you a T4 with 15.6 GB of VRAM and about 12 GB of host RAM.
> Stable Diffusion doesn't fit. This makes it fit, and gives you two ways to
> speed it up.

Don't start with quantization. Start with the constraint. Everyone understands
"doesn't fit" and "runs slow."

### 2. The architecture, as a diagram

This is where a picture *does* help — but draw the pipeline, not the output.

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

Say out loud, in this order:

- We load the model and immediately turn on the two memory tricks
  `diffusers` leaves off by default
- We shrink it to INT8, but carefully — calibrate first, leave sensitive
  layers alone, then check how far the output drifted
- We reuse features between steps so we don't compute the same thing twice
- We watch memory the whole time so failures are readable

That last point is worth dwelling on. **A tool that fails clearly is more
useful than one that doesn't fail.** Free Colab kills the kernel with no
traceback; this package tells you what went wrong and how much memory was in
use. That's a real feature and it costs nothing to show.

### 3. The numbers

These are your proof. Present them as a table, not as a graph of a cat.

**On a free Colab T4** (SDXL-Turbo, 4 steps, 512×512):

| | |
|---|---|
| Peak VRAM while loading | 6.62 GB |
| Peak VRAM while generating | 5.16 GB |
| Time per image | 2158 ms |
| Images per second | 0.46 - 0.51 |
| VRAM left over | 11.34 GB of 15.6 GB |

**Locally on an RTX 5080** (SD 1.5, 20 steps, 512×512):

| Backend | Time per image | Images/sec | Peak VRAM | vs FP16 |
|---|---|---|---|---|
| FP16 (no shrinking) | 947 ms | 1.06 | 2.64 GB | baseline |
| `quanto` | 1100 ms | 0.91 | 1.91 GB | 0.86x (slower) |
| `tensorrt` | 486 ms | 2.06 | 1.03 GB | 1.95x |

The headline is the memory column, not the latency column. **1.91 GB against
2.64 GB** is the model fitting in a place it didn't fit before.

### 4. The live run

Run the verification script in front of them. It prints everything as text, so
it works on a projector, in a shared screen, or pasted into a PR.

```bash
python examples/verification_run.py
```

It does six checks and prints a pass/fail line for each:

| Check | What it shows |
|---|---|
| 1. Loads and fits | The model loads, shrinks, and lands under 15.6 GB |
| 2. Generates | One image comes back, with timing. Nothing is saved |
| 3. Reproducible | Same seed, same output, byte for byte |
| 4. Cache works | Hit rate, how many steps were skipped |
| 5. Benchmark | Median, p95, p99, throughput, peak VRAM |
| 6. Quantization quality | How far INT8 drifted from FP16 |

The script **generates images and then throws them away on purpose**. Say that
out loud: "the numbers are the point, not the pictures."

### 5. The test suite

504 tests. That's the answer to "how do you know it works?"

```bash
pytest tests/unit -q          # fast, no GPU
pytest tests/property -q      # Hypothesis invariant checks
pytest -m "not slow and not gpu"  # skip the GPU-only ones
```

Worth saying: the property-based tests aren't there to pad the count. They
check invariants that should hold for *any* input — for example, that VRAM
accounting never exceeds the budget, and that the cache never returns a stale
entry. Those are the bugs that hide in edge cases.

---

## The two backends, and how to present them

This is where most people will ask their sharpest question, so have the answer
ready.

| | `quanto` (default) | `tensorrt` (opt-in) |
|---|---|---|
| What it does | Rewrites the weights in place | Exports to ONNX, builds a compiled engine |
| Extra host RAM | Almost none | **4 GB or more** during export |
| Works on free Colab? | Yes | Usually kills the session |
| Speed on RTX 5080 | 0.86x — slower than FP16 | 1.95x — about twice as fast |
| Peak VRAM | 1.91 GB | 1.03 GB |

**The honest framing, which is stronger than a rosy one:**

> We have two backends because there's a real tradeoff, and we picked the
> default for the case that matters most — free Colab. `quanto` never does the
> ONNX export, and that export is what eats 4 GB and kills the session. So
> `quanto` is the default.
>
> And here's the part worth being straight about: on the GPU we measured,
> `quanto` was actually *slower* than plain FP16 — 0.86x. It saves memory,
> which is the job, but it isn't a speed win. If you want speed, use
> `tensorrt`, which measured 1.95x.

Volunteering the disappointing number does more for your credibility than
every other slide combined. A reviewer who finds the 0.86x figure themselves
and knows you didn't mention it will distrust everything else you said.

---

## Questions you'll get, and short answers

**"Can I see an example image?"**
> Yes — but the interesting output is the measurement, not the picture. The
> pipeline generates images normally; I've just kept this repo free of them so
> the README shows the mechanism instead of a cat. Happy to generate one live
> and throw it away.

**"How do you know the quantized model still works?"**
> Three ways. Sensitive layers are excluded and left in FP16. After quantizing,
> the output is compared against the original and the difference is measured
> against a 0.01 threshold. And if it fails, the offending layers are named so
> you can exclude them too.

**"Isn't 0.86x just a failed optimization?"**
> For a *speed* project, yes. This isn't — the goal is making it fit on a T4.
> On memory it's a clear win: 1.91 GB against 2.64 GB. The TensorRT backend
> is there for when you want speed too.

**"What happens when it runs out of memory?"**
> You get an error naming the limit and how much was in use. That's the whole
> point of the monitoring — on free Colab a raw OOM kills the kernel and you
> get nothing.

**"How long does the build take?"**
> The first TensorRT engine build is 1-2 minutes. After that it's cached on
> disk by model, resolution and config, so repeat runs take seconds.

**"What did you actually write?"**
> All of it. ~17,500 lines across 40 files: the pipeline, the loader, the
> quantizer, the calibration engine, the cache manager, the TensorRT builder,
> plus 504 tests, an example set, a benchmark suite, and local test scripts.

---

## What to leave out

- **Generated sample images.** They make the project look like a wrapper around
  someone else's model. It isn't.
- **"2-3x faster!"** in the headline. It's 1.95x on one backend and 0.86x on
  the other, and the actual win is memory. Overclaiming here costs you the
  reviewer's trust on everything else.
- **Architecture jargon** before you've explained the problem. "SmoothQuant"
  means nothing to someone who hasn't heard it; "some layers have a few huge
  values that ruin the rounding, so we move a bit of their range into the
  weights" means something to everyone.

---

## If you do want one image

Don't add it to the repo. Add it to your slides, and caption it with what it
proves:

> **SDXL-Turbo, 4 steps, 512×512, on a free Colab T4**
> 6.62 GB VRAM to load, 5.16 GB to generate, 2158 ms per image.
> Same seed, same image, every time.

The caption carries the work. The picture is just the thing that makes people
remember which project you meant.
