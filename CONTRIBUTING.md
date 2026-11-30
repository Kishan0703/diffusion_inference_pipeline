# Contributing

Thanks for helping out. This project is built for NVIDIA T4 GPUs on free
Google Colab, so most changes get judged by one simple question: does it still
work inside 15.6 GB of VRAM and about 12 GB of computer RAM?

## Getting set up

```bash
git clone https://github.com/Kishan0703/diffusion_inference_pipeline.git
cd diffusion_inference_pipeline
pip install -e ".[dev]"
```

If you want to work on the `tensorrt` backend, add that extra too:

```bash
pip install -e ".[dev,tensorrt]"
```

## Running the tests

```bash
pytest                                    # everything
pytest tests/unit                         # fast tests
pytest tests/property                     # property-based tests
pytest -m "not slow and not gpu"          # skip slow and GPU-only tests
```

The tests live in three places:

| Folder | What it is |
|---|---|
| `tests/unit` | Tests for one file at a time. No GPU needed. |
| `tests/property` | Uses Hypothesis to check rules that should hold for any input. |
| `tests/integration` | Runs the whole thing end to end. |

Most unit and property tests run fine without a GPU. The integration and
performance tests need a CUDA card with roughly 10 GB free.

## Test labels

- `slow` — takes a while to run
- `gpu` — needs a GPU

Please label new slow or GPU-only tests so people without a GPU can still run
the suite.

## Code style

- Run `ruff` to format and lint before opening a pull request.
- Add type hints to public functions.
- Write docstrings that explain what the code does, not just repeat its name.

## What would help most

1. **LCM-LoRA support** — planned for v0.2.0, details in the
   [Roadmap](ROADMAP.md).
2. **Benchmark results** — running the benchmark suite on a real T4 and
   sharing the numbers helps a lot. Right now we've only published numbers for
   a few setups.
3. **Documentation** — better examples and walkthroughs.
4. **More tests** — especially property tests around the memory limits and the
   quality checks.

## Commit messages

Keep it short, and put the area in brackets:

```
feat(quantizer): support min-max calibration
fix(cache): free evicted tensors sooner
docs: explain the quanto vs tensorrt difference
```

## Pull requests

1. Open an issue first if it's anything bigger than a bug fix.
2. Keep it focused. Unrelated cleanups belong in a separate pull request.
3. Make sure `pytest` passes and your change has a test.
4. If your change touches the code that runs during generation, say what it does
   to memory use.

## License

By contributing, you agree that your work is licensed under the MIT License.
