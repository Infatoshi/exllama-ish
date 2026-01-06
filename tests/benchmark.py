"""
Performance benchmarks for exllamav4 operations
"""

import mlx.core as mx
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from exl4_ops import (
    pack_4bit,
    dequantize_4bit,
    rms_norm,
    scaled_dot_product_attention,
    precompute_rope_cache,
    apply_rope,
    EXL4Linear,
)


def benchmark(name, func, warmup=5, iterations=100):
    """Run a benchmark and report results."""
    # Warmup
    for _ in range(warmup):
        func()
        mx.eval(func())

    # Benchmark
    start = time.perf_counter()
    for _ in range(iterations):
        result = func()
        mx.eval(result)
    end = time.perf_counter()

    avg_ms = (end - start) / iterations * 1000
    print(f"{name}: {avg_ms:.3f} ms/iter ({iterations} iters)")
    return avg_ms


def bench_rms_norm():
    """Benchmark RMS normalization."""
    print("\n=== RMS Norm Benchmarks ===")

    for hidden_size in [2048, 4096, 8192]:
        x = mx.random.normal((1, hidden_size))
        weight = mx.ones((hidden_size,))

        benchmark(
            f"RMSNorm (1, {hidden_size})",
            lambda x=x, w=weight: rms_norm(x, w)
        )


def bench_attention():
    """Benchmark attention operation."""
    print("\n=== Attention Benchmarks ===")

    configs = [
        (1, 1, 32, 128),     # Single token decode
        (1, 128, 32, 128),   # Short prefill
        (1, 512, 32, 128),   # Medium prefill
        (1, 2048, 32, 128),  # Long prefill
    ]

    for batch, seq, heads, dim in configs:
        q = mx.random.normal((batch, seq, heads, dim))
        k = mx.random.normal((batch, seq, heads, dim))
        v = mx.random.normal((batch, seq, heads, dim))

        benchmark(
            f"Attention ({batch}, {seq}, {heads}, {dim})",
            lambda q=q, k=k, v=v: scaled_dot_product_attention(q, k, v, is_causal=True)
        )


def bench_quantized_linear():
    """Benchmark quantized linear layer."""
    print("\n=== Quantized Linear Benchmarks ===")

    configs = [
        (4096, 4096),   # Hidden -> Hidden
        (4096, 11008),  # Hidden -> MLP intermediate (Llama)
        (4096, 14336),  # Hidden -> MLP intermediate (Qwen)
    ]

    for in_f, out_f in configs:
        # Create layer with random quantized weights
        layer = EXL4Linear(in_f, out_f)
        weights = mx.random.normal((out_f, in_f)) * 0.1
        weights = weights.astype(mx.float16)
        weight_q = pack_4bit(weights)
        layer.load_weights({"weight_q": weight_q})

        x = mx.random.normal((1, in_f))

        benchmark(
            f"EXL4Linear ({in_f} -> {out_f})",
            lambda x=x, layer=layer: layer(x)
        )


def bench_dequantize():
    """Benchmark dequantization."""
    print("\n=== Dequantization Benchmarks ===")

    for K in [4096, 8192, 14336]:
        N = 4096
        packed = mx.random.randint(0, 2**32, shape=(N, K // 8), dtype=mx.uint32)

        benchmark(
            f"Dequant4bit ({N}, {K})",
            lambda p=packed, k=K: dequantize_4bit(p, k)
        )


def bench_rope():
    """Benchmark RoPE operations."""
    print("\n=== RoPE Benchmarks ===")

    head_dim = 128
    cos_cache, sin_cache = precompute_rope_cache(8192, head_dim)

    for seq_len in [1, 128, 512, 2048]:
        batch, heads = 1, 32
        x = mx.random.normal((batch, seq_len, heads, head_dim))
        positions = mx.tile(mx.arange(seq_len)[None, :], (batch, 1))

        benchmark(
            f"RoPE ({batch}, {seq_len}, {heads}, {head_dim})",
            lambda x=x, c=cos_cache, s=sin_cache, p=positions: apply_rope(x, c, s, p)
        )


def estimate_throughput():
    """Estimate token throughput for a typical 7B model."""
    print("\n=== Throughput Estimation (7B Model) ===")

    # Typical 7B config
    hidden = 4096
    intermediate = 11008
    heads = 32
    head_dim = 128
    layers = 32

    # Single token generation profile
    batch = 1
    seq = 1

    # Time components
    times = {}

    # RMS Norm (2 per layer)
    x = mx.random.normal((batch, hidden))
    weight = mx.ones((hidden,))
    times['rms_norm'] = benchmark("RMSNorm", lambda: rms_norm(x, weight)) * 2 * layers

    # Attention (per layer)
    q = mx.random.normal((batch, seq, heads, head_dim))
    k = mx.random.normal((batch, seq, heads, head_dim))
    v = mx.random.normal((batch, seq, heads, head_dim))
    times['attention'] = benchmark("Attention", lambda: scaled_dot_product_attention(q, k, v)) * layers

    # QKV projection (quantized, per layer)
    qkv = EXL4Linear(hidden, hidden * 3)
    qkv_weights = mx.random.normal((hidden * 3, hidden)) * 0.1
    qkv.load_weights({"weight_q": pack_4bit(qkv_weights.astype(mx.float16))})
    x_proj = mx.random.normal((batch, hidden))
    times['qkv'] = benchmark("QKV Proj", lambda: qkv(x_proj)) * layers

    # MLP (quantized, per layer)
    mlp_up = EXL4Linear(hidden, intermediate)
    mlp_up_w = mx.random.normal((intermediate, hidden)) * 0.1
    mlp_up.load_weights({"weight_q": pack_4bit(mlp_up_w.astype(mx.float16))})
    times['mlp_up'] = benchmark("MLP Up", lambda: mlp_up(x_proj)) * layers

    mlp_down = EXL4Linear(intermediate, hidden)
    mlp_down_w = mx.random.normal((hidden, intermediate)) * 0.1
    mlp_down.load_weights({"weight_q": pack_4bit(mlp_down_w.astype(mx.float16))})
    x_inter = mx.random.normal((batch, intermediate))
    times['mlp_down'] = benchmark("MLP Down", lambda: mlp_down(x_inter)) * layers

    total_ms = sum(times.values())
    tokens_per_sec = 1000 / total_ms

    print(f"\nEstimated decode throughput: {tokens_per_sec:.1f} tokens/sec")
    print(f"Total time per token: {total_ms:.2f} ms")
    print("\nBreakdown:")
    for name, t in times.items():
        print(f"  {name}: {t:.2f} ms ({t/total_ms*100:.1f}%)")


def main():
    print("=" * 60)
    print("exllamav4 Performance Benchmarks")
    print(f"Device: Apple Silicon (MLX)")
    print("=" * 60)

    bench_rms_norm()
    bench_attention()
    bench_dequantize()
    bench_rope()
    bench_quantized_linear()

    estimate_throughput()


if __name__ == "__main__":
    main()
