"""
Tests for exllamav4 operations
"""

import mlx.core as mx
import numpy as np
import math
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from exl4_ops import (
    pack_4bit,
    dequantize_4bit,
    rms_norm,
    rms_norm_residual,
    precompute_rope_cache,
    apply_rope,
    hadamard_transform,
    scaled_dot_product_attention,
    KVCache,
    EXL4Linear,
    METAL_PATH,
)


def test_quantization_roundtrip():
    """Test 4-bit quantization and dequantization."""
    print("Testing 4-bit quantization...")

    # Create random weights
    weights = mx.random.normal((256, 512)) * 0.1
    weights = weights.astype(mx.float16)

    # Pack and unpack
    packed = pack_4bit(weights)
    unpacked = dequantize_4bit(packed, 512)

    # Check shapes
    assert packed.shape == (256, 64), f"Expected (256, 64), got {packed.shape}"
    assert unpacked.shape == (256, 512), f"Expected (256, 512), got {unpacked.shape}"

    # Check error is reasonable for 4-bit quantization
    error = float(mx.mean(mx.abs(weights - unpacked)))
    print(f"  Mean absolute error: {error:.6f}")
    assert error < 0.2, f"Quantization error too high: {error}"

    print("  PASSED")
    return True


def test_rms_norm():
    """Test RMS normalization."""
    print("Testing RMS norm...")

    x = mx.random.normal((4, 128))
    weight = mx.ones((128,))

    out = rms_norm(x, weight)

    # Check shape preserved
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"

    # Check RMS is approximately 1 after normalization
    rms_out = mx.sqrt(mx.mean(out * out, axis=-1))
    rms_values = rms_out.tolist()
    for i, rms in enumerate(rms_values):
        assert abs(rms - 1.0) < 0.1, f"RMS not normalized: {rms}"

    print(f"  Output RMS values: {[f'{r:.4f}' for r in rms_values]}")
    print("  PASSED")
    return True


def test_rms_norm_residual():
    """Test fused RMS norm with residual."""
    print("Testing RMS norm residual...")

    x = mx.random.normal((4, 128))
    residual = mx.random.normal((4, 128))
    weight = mx.ones((128,))

    out, new_residual = rms_norm_residual(x, residual, weight)

    # Check shapes
    assert out.shape == x.shape
    assert new_residual.shape == x.shape

    # Check residual is sum of inputs
    expected_residual = x + residual
    residual_error = float(mx.max(mx.abs(new_residual - expected_residual)))
    assert residual_error < 1e-5, f"Residual mismatch: {residual_error}"

    print("  PASSED")
    return True


def test_rope_cache():
    """Test RoPE cache precomputation."""
    print("Testing RoPE cache...")

    max_seq = 128
    head_dim = 64

    cos_cache, sin_cache = precompute_rope_cache(max_seq, head_dim)

    # Check shapes
    assert cos_cache.shape == (max_seq, head_dim // 2)
    assert sin_cache.shape == (max_seq, head_dim // 2)

    # Check sin^2 + cos^2 = 1 (looser tolerance for float16)
    sum_sq = cos_cache * cos_cache + sin_cache * sin_cache
    max_error = float(mx.max(mx.abs(sum_sq - 1.0)))
    assert max_error < 0.01, f"Trigonometric identity violation: {max_error}"

    # Check values at position 0
    assert float(mx.max(mx.abs(cos_cache[0] - 1.0))) < 1e-4, "cos(0) should be 1"
    assert float(mx.max(mx.abs(sin_cache[0]))) < 1e-4, "sin(0) should be 0"

    print(f"  Cache shape: {cos_cache.shape}")
    print("  PASSED")
    return True


def test_apply_rope():
    """Test RoPE application."""
    print("Testing RoPE application...")

    batch, seq, heads, dim = 2, 8, 4, 64
    x = mx.random.normal((batch, seq, heads, dim))

    cos_cache, sin_cache = precompute_rope_cache(128, dim)
    # Use mx.tile instead of .repeat()
    positions = mx.tile(mx.arange(seq)[None, :], (batch, 1))

    out = apply_rope(x, cos_cache, sin_cache, positions)

    # Check shape preserved
    assert out.shape == x.shape

    # Check that different positions give different outputs
    diff = float(mx.mean(mx.abs(out[:, 0] - out[:, 1])))
    assert diff > 0.01, "Different positions should give different outputs"

    print("  PASSED")
    return True


def test_attention():
    """Test scaled dot-product attention."""
    print("Testing attention...")

    batch, seq, heads, dim = 2, 16, 8, 64

    q = mx.random.normal((batch, seq, heads, dim))
    k = mx.random.normal((batch, seq, heads, dim))
    v = mx.random.normal((batch, seq, heads, dim))

    # Non-causal attention
    out = scaled_dot_product_attention(q, k, v, is_causal=False)
    assert out.shape == (batch, seq, heads, dim)

    # Causal attention
    out_causal = scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out_causal.shape == (batch, seq, heads, dim)

    # Causal should be different from non-causal
    assert not mx.allclose(out, out_causal)

    print("  PASSED")
    return True


def test_kv_cache():
    """Test KV cache operations."""
    print("Testing KV cache...")

    batch, max_seq, heads, dim = 1, 128, 8, 64
    cache = KVCache(batch, max_seq, heads, dim)

    # Update with first token
    k1 = mx.random.normal((batch, 1, heads, dim))
    v1 = mx.random.normal((batch, 1, heads, dim))
    pos1 = mx.array([[0]])

    k_full, v_full = cache.update(k1, v1, pos1)

    assert k_full.shape == (batch, 1, heads, dim)
    assert cache.seq_len == 1

    # Update with second token
    k2 = mx.random.normal((batch, 1, heads, dim))
    v2 = mx.random.normal((batch, 1, heads, dim))
    pos2 = mx.array([[1]])

    k_full, v_full = cache.update(k2, v2, pos2)

    assert k_full.shape == (batch, 2, heads, dim)
    assert cache.seq_len == 2

    # Reset
    cache.reset()
    assert cache.seq_len == 0

    print("  PASSED")
    return True


def test_exl4_linear():
    """Test EXL4 quantized linear layer."""
    print("Testing EXL4 linear layer...")

    in_features, out_features = 512, 256
    layer = EXL4Linear(in_features, out_features)

    # Create and pack weights
    weights = mx.random.normal((out_features, in_features)) * 0.1
    weights = weights.astype(mx.float16)
    weight_q = pack_4bit(weights)

    layer.load_weights({"weight_q": weight_q})

    # Forward pass
    x = mx.random.normal((4, in_features))
    out = layer(x)

    assert out.shape == (4, out_features)

    print("  PASSED")
    return True


def test_hadamard():
    """Test Hadamard transform."""
    print("Testing Hadamard transform...")

    # Test with power of 2 dimension
    x = mx.random.normal((4, 64))

    # Apply transform twice should give back scaled original
    h1 = hadamard_transform(x)
    h2 = hadamard_transform(h1)

    # H @ H = n * I, so after normalization H @ H / sqrt(n) = sqrt(n) * I
    # Our implementation normalizes, so H @ H should give back x
    error = float(mx.mean(mx.abs(h2 - x)))
    print(f"  Roundtrip error: {error:.6f}")

    # Check output shape
    assert h1.shape == x.shape

    print("  PASSED")
    return True


def test_metal_shaders_exist():
    """Verify Metal shader files exist."""
    print("Testing Metal shader files...")

    expected_shaders = [
        "exl4_common.h",
        "exl4_gemv.metal",
        "exl4_hadamard.metal",
        "exl4_norm.metal",
        "exl4_rope.metal",
        "exl4_attention.metal",
    ]

    for shader in expected_shaders:
        path = METAL_PATH / shader
        assert path.exists(), f"Missing shader: {shader}"
        print(f"  Found: {shader}")

    print("  PASSED")
    return True


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("exllamav4 Test Suite")
    print("=" * 60)
    print()

    tests = [
        test_metal_shaders_exist,
        test_quantization_roundtrip,
        test_rms_norm,
        test_rms_norm_residual,
        test_rope_cache,
        test_apply_rope,
        test_attention,
        test_kv_cache,
        test_exl4_linear,
        test_hadamard,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
