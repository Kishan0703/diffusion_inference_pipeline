# Roadmap

What works now, and what's coming next.

## Right now (v0.1.0)

### Models that work

- **Stable Diffusion 1.5** (`runwayml/stable-diffusion-v1-5`)
- **SDXL-Turbo** (`stabilityai/sdxl-turbo`)

### Sizes that work

| Size | Models |
|---|---|
| 512×512 | SD 1.5, SDXL-Turbo |
| 768×768 | SD 1.5, SDXL-Turbo |
| 1024×1024 | SDXL-Turbo only — tight on a T4 |

### Features

- INT8 shrinking using the TensorRT Model Optimizer
- Feature caching to skip repeated work
- Memory monitoring that stops you at the 15.6 GB T4 limit
- Presets for each model and size
- Property-based tests to check the important things stay true

---

## Next: LCM and LCM-LoRA (v0.2.0)

### Why

LCM (Latent Consistency Models) are built to be hard to break. They need fewer
steps than normal models and they hold up well when the numbers get smaller.
That second part matters to us — it means INT8 shrinking is less likely to hurt
the picture.

### What we found

1. **Shrinking works.** OpenVINO and NNCF have both done INT8 on LCM models
   successfully with the output still looking right. LCM's training method makes
   it naturally resistant to losing precision.

2. **NVIDIA supports it.** There are official TensorRT engines for SDXL-LCM and
   SDXL-LCM-LoRA at
   [stabilityai/stable-diffusion-xl-1.0-tensorrt](https://huggingface.co/stabilityai/stable-diffusion-xl-1.0-tensorrt).

3. **It's fast on good GPUs.** NVIDIA's published numbers for LCM with
   TensorRT, 4 steps at 1024×1024:
   - A100: 426 ms total
   - H100: 234 ms total
   - T4: not published, but we expect around 1-2 seconds for 4 steps at
     512×512

4. **LCM-LoRA works on any model.** It's an add-on, not a whole new model, so
   you can bolt it onto an SD or SDXL fine-tune. It cuts steps from 25-50 down
   to 2-8.

### What we'd build

```python
# The API we're aiming for
from diffusion_trt import OptimizedPipeline, PipelineConfig

config = PipelineConfig(
    model_id="stabilityai/stable-diffusion-xl-base-1.0",
    enable_int8=True,
    enable_caching=True,
    use_lcm_lora=True,      # NEW: applies LCM-LoRA for you
    num_inference_steps=4,  # LCM likes 2-8 steps
    guidance_scale=1.5,     # LCM likes about 1.5
)

pipeline = OptimizedPipeline.from_pretrained(config.model_id, config=config)
```

### Which LCM-LoRA versions

- `latent-consistency/lcm-lora-sdxl` — for SDXL base
- `latent-consistency/lcm-lora-sd15` — for SD 1.5, if it exists

### What we want it to hit on a T4

| Setup | Steps | Target time | Size |
|---|---|---|---|
| SDXL + LCM-LoRA + INT8 | 4 | under 1.5s | 512×512 |
| SDXL + LCM-LoRA + INT8 | 4 | under 2.5s | 768×768 |
| SD 1.5 + LCM-LoRA + INT8 | 4 | under 0.8s | 512×512 |

### Tasks

1. **Load LCM-LoRA** in the model loader
   - Download it from HuggingFace automatically
   - Merge the LoRA weights into the base model
   - Let people pick how strong the LoRA is (default 1.0)

2. **Support the LCMScheduler** in the pipeline
   - Notice it's an LCM model and switch schedulers
   - Default the guidance scale to about 1.5
   - Default the steps to 4

3. **Check INT8 and LCM-LoRA together**
   - Make sure shrinking doesn't ruin the picture
   - Try a bunch of prompts and seeds
   - Measure memory on a T4

4. **Add LCM presets** to `presets.py`
   - `SDXL_LCM_512`, `SDXL_LCM_768`, `SD15_LCM_512`

---

## After that: SDXL-Lightning (v0.3.0)

### Why

SDXL-Lightning is from ByteDance. It uses a different training trick — it pits
the model against itself to make it learn faster. It makes good 1024px images
in 2-8 steps.

### How it differs from LCM

- LCM uses consistency distillation, Lightning uses adversarial training
- It comes as a full model *and* as a LoRA
- Usually looks better than LCM at the same number of steps

### What we'd build

- Support for the `ByteDance/SDXL-Lightning` LoRAs (2-step, 4-step, 8-step)
- Set up the right scheduler automatically
- Compare LCM and Lightning side by side on a T4

---

## Further out: Hyper-SD (v0.4.0)

### Why

Hyper-SD is also from ByteDance. It mixes consistency distillation with
adversarial training, so it goes faster than either of the above.

### What we'd build

- Support for Hyper-SD LoRAs
- Generate images in a single step
- Compare the quality of Hyper-SD, LCM and Lightning

---

## Things we won't do (T4 limits)

These are off the table because a T4 can't run them well.

### SD3 and SD3.5 Large

- SD3.5 Large works best with FP8
- The T4 is a Turing GPU, which has no FP8 tensor cores
- It needs more VRAM than a T4's 15.6 GB

### FLUX

- FLUX.1 needs 24 GB of VRAM or more to run comfortably
- There's no room for it on a free Colab T4

### 1024×1024 with everything switched on

- 1024×1024 plus INT8 plus caching gets right up against the limit
- 512×512 or 768×768 is the safer choice

---

## Contributing

Things that would help most:

1. **LCM-LoRA** — the v0.2.0 work above
2. **Benchmark numbers** — run the benchmark suite on a real T4 and share them
3. **Documentation** — clearer examples and walkthroughs
4. **Tests** — more property tests for the tricky edges

To get set up, clone the repo and install it with the dev extra:

```bash
git clone https://github.com/Kishan0703/diffusion_inference_pipeline.git
cd diffusion_inference_pipeline
pip install -e ".[dev]"
```

Then run the tests with `pytest`. Most of them don't need a GPU. The ones that
do are marked `gpu`, so you can skip them with
`pytest -m "not slow and not gpu"`.

---

## Version history

- **v0.1.0** (current) — SD 1.5, SDXL-Turbo, INT8, feature caching
- **v0.2.0** (planned) — LCM and LCM-LoRA
- **v0.3.0** (planned) — SDXL-Lightning
- **v0.4.0** (planned) — Hyper-SD
