# Contributing to t4-diffusion

Thanks for your interest in improving `t4-diffusion`. This project targets
NVIDIA T4 GPUs on Google Colab's free tier, so most changes are judged by
whether they keep working inside a 15.6GB VRAM and ~12GB host RAM budget.

## Getting set up

```bash
git clone https://github.com/Kishan0703/diffusion_inference_pipeline.git
cd diffusion_inference_pipeline
pip install -e ".[dev]"
```

For the opt-in TensorRT backend, install the extra as well:

```bash
pip install -e ".[dev,tensorrt]"
```

## Running the tests

```bash
pytest                                    # everything
pytest tests/unit                         # fast unit tests
pytest tests/property                     # property-based tests (Hypothesis)
pytest -m "not slow and not gpu"          # skip the slow/GPU-marked tests
```

Tests are split into three groups:

| Directory | Purpose |
|---|---|
| `tests/unit` | Isolated tests for a single module, no GPU required |
| `tests/property` | Hypothesis-driven invariant checks |
| `tests/integration` | End-to-end runs, marked `slow` and/or `gpu` |

Most unit and property tests run without a GPU. The integration and
performance tests need a CUDA device with roughly 10GB of free VRAM.

## Test markers

- `slow` — takes a noticeable amount of time
- `gpu` — requires a CUDA-capable device

Please mark new long-running or GPU-dependent tests so contributors without a
GPU can still run the suite.

## Code style

- Format and lint with `ruff` before opening a pull request.
- Keep type hints on public functions.
- Docstrings should describe the behaviour, not restate the function name.

## Priority areas

1. **LCM-LoRA integration** — planned for v0.2.0, see the [Roadmap](ROADMAP.md).
2. **Benchmark data** — running the suite on a real T4 and sharing the numbers
   is genuinely useful, since the published figures cover only a handful of
   configurations.
3. **Documentation** — clearer examples and tutorials.
4. **Testing** — more property tests, especially around the VRAM and
   quantisation-error boundaries.

## Commit messages

Use a short imperative summary, optionally scoped by area:

```
feat(quantizer): support min-max calibration
fix(cache): release evicted tensors promptly
docs: clarify the quanto vs tensorrt tradeoff
```

## Pull requests

1. Open an issue first for anything larger than a bug fix.
2. Keep the change focused — unrelated cleanups belong in a separate PR.
3. Make sure `pytest` passes and new behaviour is covered by a test.
4. Describe the effect on VRAM and host RAM usage if your change affects the
   runtime path.

## License

By contributing, you agree that your contributions will be licensed under the
MIT License.
