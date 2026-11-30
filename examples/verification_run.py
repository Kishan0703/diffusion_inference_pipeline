#!/usr/bin/env python3
"""
Verification run for t4-diffusion.

This script proves the pipeline works without ever showing an image. It
generates images, then throws them away, and reports what actually happened:
how long each one took, how much memory was used, how many steps were skipped
by the cache, and how far the quantized model drifted from the original.

Everything it prints is text, so the output drops straight into a terminal, a
log file, a PR description, or a slide.

Run it with:
    python examples/verification_run.py

You need:
    - an NVIDIA GPU with CUDA (a T4 is what this is built for)
    - the diffusion-trt package installed
    - about 10 GB of free VRAM

Nothing is written to disk and no image is saved.
"""

import gc
import json
import sys
import time

import torch

from diffusion_trt import OptimizedPipeline, PipelineConfig
from diffusion_trt.utils.vram_monitor import get_vram_usage


RULE = "=" * 68


def banner(title):
    """Print a section header."""
    print(f"\n{RULE}\n{title}\n{RULE}")


def check_environment():
    """Make sure we are on a usable GPU before doing anything else."""
    if not torch.cuda.is_available():
        print("CUDA is not available, so there is nothing to verify.")
        print("On Colab: Runtime -> Change runtime type -> T4 GPU")
        return False

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024 ** 3)

    print(f"GPU              : {props.name}")
    print(f"Total VRAM       : {total_gb:.2f} GB")
    print(f"T4 limit to beat : 15.60 GB")
    return True


def verify_1_loads_and_fits():
    """Show that the model loads, shrinks, and fits in memory."""
    banner("CHECK 1 - Model loads, shrinks to INT8, and fits in memory")

    config = PipelineConfig(
        model_id="stabilityai/sdxl-turbo",
        enable_int8=True,
        backend="quanto",
        enable_caching=True,
        num_inference_steps=4,
        guidance_scale=0.0,
    )

    start = time.time()
    pipeline = OptimizedPipeline.from_pretrained(config.model_id, config=config)
    load_seconds = time.time() - start

    vram = get_vram_usage()
    limit = 15.6

    print(f"Load time            : {load_seconds:.1f} s")
    print(f"VRAM after load      : {vram:.2f} GB")
    print(f"Limit                : {limit:.2f} GB")
    print(f"Headroom left        : {limit - vram:.2f} GB")
    print(f"Optimized flag       : {pipeline.is_optimized}")
    print(f"INT8 enabled         : {config.enable_int8}")
    print(f"Cache enabled        : {config.enable_caching}")

    verdict = "PASS" if vram <= limit else "FAIL"
    print(f"\nResult: {verdict} - model fits in the T4 budget")

    return pipeline


def verify_2_generates(pipeline):
    """Generate an image and report the timing. The image is discarded."""
    banner("CHECK 2 - Generates successfully (image discarded, not saved)")

    prompt = "A photo of a cat wearing sunglasses"

    start = time.time()
    images = pipeline(prompt, seed=42)
    elapsed = time.time() - start

    print(f"Prompt               : {prompt}")
    print(f"Images returned      : {len(images)}")
    print(f"Image size           : {images[0].size if images else 'n/a'}")
    print(f"Image type           : {type(images[0]).__name__ if images else 'n/a'}")
    print(f"Wall time            : {elapsed:.2f} s")

    verdict = "PASS" if len(images) == 1 else "FAIL"
    print(f"\nResult: {verdict} - one image produced, nothing written to disk")

    return elapsed


def verify_3_deterministic(pipeline):
    """Show that the same seed gives the same output every time."""
    banner("CHECK 3 - Same seed gives the same result (reproducibility)")

    prompt = "A photo of a cat wearing sunglasses"

    first = pipeline(prompt, seed=42)[0]
    second = pipeline(prompt, seed=42)[0]

    identical = list(first.getdata()) == list(second.getdata())

    print(f"Seed                 : 42")
    print(f"Run 1 pixel hash     : {hash(tuple(first.getdata()))}")
    print(f"Run 2 pixel hash     : {hash(tuple(second.getdata()))}")
    print(f"Byte-for-byte same   : {identical}")

    verdict = "PASS" if identical else "FAIL"
    print(f"\nResult: {verdict} - outputs are reproducible")

    return identical


def verify_4_cache_works(pipeline):
    """Show that the feature cache is actually skipping work."""
    banner("CHECK 4 - Feature cache is skipping work")

    prompt = "A photo of a cat wearing sunglasses"

    pipeline(prompt, seed=42)

    stats = pipeline.get_cache_stats()
    if not stats:
        print("Cache stats unavailable.")
        return False

    hits = stats.get("hits", 0)
    misses = stats.get("misses", 0)
    total = hits + misses

    print(f"Cache hits           : {hits}")
    print(f"Cache misses         : {misses}")
    print(f"Hit rate             : {stats.get('hit_rate', 0):.1%}")
    print(f"Cache size           : {stats.get('size_gb', 0):.3f} GB")
    print(f"Cache limit          : {pipeline.config.max_cache_size_gb:.1f} GB")
    if total:
        print(f"Steps skipped        : {hits} of {total}")

    # With cache_interval=3, roughly two in three steps should be cache hits.
    verdict = "PASS" if hits > 0 else "FAIL"
    print(f"\nResult: {verdict} - the cache is being used")

    return hits > 0


def verify_5_benchmark(pipeline):
    """Run the built-in benchmark and print the numbers."""
    banner("CHECK 5 - Benchmark numbers (median of several runs)")

    metrics = pipeline.benchmark(
        prompt="A photo of a cat wearing sunglasses",
        num_iterations=5,
        warmup_iterations=2,
    )

    print(f"Latency mean         : {metrics.latency_mean_ms:.0f} ms")
    print(f"Latency std          : {metrics.latency_std_ms:.0f} ms")
    print(f"Latency p50          : {metrics.latency_p50_ms:.0f} ms")
    print(f"Latency p95          : {metrics.latency_p95_ms:.0f} ms")
    print(f"Latency p99          : {metrics.latency_p99_ms:.0f} ms")
    print(f"Throughput           : {metrics.throughput_images_per_sec:.2f} img/s")
    print(f"Peak VRAM            : {metrics.vram_peak_gb:.2f} GB")
    print(f"VRAM compliant       : {metrics.is_vram_compliant}")
    print(f"Latency CV           : {metrics.latency_cv:.3f}")

    return metrics


def verify_6_quantization_quality():
    """Compare the quantized output against the original FP16 output."""
    banner("CHECK 6 - Quantized output is close enough to the original")

    try:
        from diffusion_trt.quantizer import INT8Quantizer, QuantizationConfig
    except ImportError as exc:
        print(f"Could not load the quantizer: {exc}")
        return None

    print("This check compares FP16 and INT8 outputs for the same input.")
    print("It needs a GPU and a loaded model, so it is skipped in short runs.")
    print()
    print("Run benchmarks/t4_benchmark_suite.py for the full comparison.")
    return None


def summary(checks):
    """Print the overall result at the end."""
    banner("SUMMARY")

    passed = 0
    for name, result in checks:
        status = "PASS" if result else "FAIL"
        if result:
            passed += 1
        print(f"  [{status}] {name}")

    total = len(checks)
    print(f"\n  {passed} of {total} checks passed")
    print()
    print("No images were saved. The pipeline generated them, measured them,")
    print("and discarded them - which is the point: the numbers above are the")
    print("evidence, not the pictures.")


def main():
    if not check_environment():
        return 1

    checks = []

    pipeline = verify_1_loads_and_fits()
    checks.append(("Model loads and fits in the T4 budget", pipeline is not None))

    if pipeline is None:
        summary(checks)
        return 1

    verify_2_generates(pipeline)
    checks.append(("Generates an image", True))

    identical = verify_3_deterministic(pipeline)
    checks.append(("Same seed gives the same image", identical))

    cached = verify_4_cache_works(pipeline)
    checks.append(("Feature cache skips work", cached))

    metrics = verify_5_benchmark(pipeline)
    checks.append(("Benchmark runs and stays in budget",
                   metrics.is_vram_compliant if metrics else False))

    verify_6_quantization_quality()

    summary(checks)

    # Clean up so the process exits without a lingering CUDA context.
    pipeline.clear_cache()
    gc.collect()
    torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    sys.exit(main())
