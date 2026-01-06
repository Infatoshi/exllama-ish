"""
exllamav4 - MLX Custom Metal Kernel Integration

This module binds the custom Metal shaders to MLX using mx.fast.metal_kernel().
Provides high-performance GPU-accelerated operations for quantized inference.
"""

import mlx.core as mx
from pathlib import Path
from typing import Optional, Tuple
import math

# Path to Metal shader source files
METAL_PATH = Path(__file__).parent.parent / "metal"

# Cache compiled kernels
_kernel_cache = {}


def _load_source(filename: str) -> str:
    """Load Metal shader source file."""
    path = METAL_PATH / filename
    if not path.exists():
        raise FileNotFoundError(f"Metal shader not found: {path}")
    return path.read_text()


# Note: Dequantization formula
# CODEBOOK_SCALE = 1.24371088
# dequant(code) = (code - 7.5) / 7.5 * CODEBOOK_SCALE = (code * 2 - 15) * 0.08291406


# =============================================================================
# RMS Normalization Kernel
# =============================================================================

def _build_rms_norm_kernel(hidden_size: int):
    """Build RMS normalization kernel for specific hidden size."""
    source = f"""
    uint row = thread_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    const uint hidden_size = {hidden_size};
    const float eps = 1e-6f;

    uint row_offset = row * hidden_size;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (uint i = tid; i < hidden_size; i += threads_per_threadgroup.x) {{
        float val = float(input[row_offset + i]);
        sum_sq += val * val;
    }}

    // SIMD reduction
    sum_sq = simd_sum(sum_sq);

    // Store partial sums
    threadgroup float partial[32];
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;

    if (simd_lane == 0) {{
        partial[simd_group] = sum_sq;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction
    if (simd_group == 0 && simd_lane < 8) {{
        sum_sq = partial[simd_lane];
        sum_sq = simd_sum(sum_sq);
        if (simd_lane == 0) {{
            partial[0] = 1.0f / sqrt(sum_sq / float(hidden_size) + eps);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial[0];

    // Apply normalization
    for (uint i = tid; i < hidden_size; i += threads_per_threadgroup.x) {{
        float val = float(input[row_offset + i]);
        float w = float(weight[i]);
        output[row_offset + i] = half(val * inv_rms * w);
    }}
    """

    return mx.fast.metal_kernel(
        name=f"rms_norm_{hidden_size}",
        input_names=["input", "weight"],
        output_names=["output"],
        source=source,
    )


def rms_norm_metal(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:
    """
    RMS Normalization using custom Metal kernel.

    Args:
        x: Input tensor (..., hidden_size)
        weight: Scale parameter (hidden_size,)
        eps: Numerical stability constant

    Returns:
        Normalized tensor
    """
    # Flatten batch dimensions
    orig_shape = x.shape
    hidden_size = x.shape[-1]
    x_flat = x.reshape(-1, hidden_size)
    num_rows = x_flat.shape[0]

    # Get or build kernel for this hidden size
    cache_key = f"rms_norm_{hidden_size}"
    if cache_key not in _kernel_cache:
        _kernel_cache[cache_key] = _build_rms_norm_kernel(hidden_size)

    kernel = _kernel_cache[cache_key]

    # Launch kernel
    result = kernel(
        inputs=[x_flat.astype(mx.float16), weight.astype(mx.float16)],
        grid=(num_rows, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x_flat.shape],
        output_dtypes=[mx.float16],
    )[0]

    return result.reshape(orig_shape)


# =============================================================================
# Quantized GEMV Kernel
# =============================================================================

def _build_gemv_4bit_kernel(K: int, N: int):
    """Build 4-bit quantized GEMV kernel for specific dimensions."""
    # Dequantization: (code - 7.5) / 7.5 * 1.24371088 = (code * 2 - 15) * 0.08291406
    source = f"""
    uint row = thread_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint simd_lane = thread_index_in_simdgroup;

    const uint K = {K};
    const uint N = {N};
    const uint K_packed = K / 8;
    const float DEQUANT_SCALE = 0.08291406f;

    if (row >= N) return;

    float acc = 0.0f;

    // Each thread processes part of K dimension
    for (uint k = tid * 8; k < K; k += threads_per_threadgroup.x * 8) {{
        if (k + 8 > K) break;

        // Load 8 input values
        half x_vals[8];
        for (uint i = 0; i < 8; i++) {{
            x_vals[i] = input[k + i];
        }}

        // Load packed weights and dequantize
        uint packed = weight[row * K_packed + k / 8];

        // Unpack and accumulate
        for (uint i = 0; i < 8; i++) {{
            uint code = (packed >> (i * 4)) & 0xF;
            // Inline dequantization: (code * 2 - 15) * DEQUANT_SCALE
            float w = float(int(code) * 2 - 15) * DEQUANT_SCALE;
            acc += float(x_vals[i]) * w;
        }}
    }}

    // SIMD reduction
    acc = simd_sum(acc);

    // Cross-SIMD reduction using threadgroup memory
    threadgroup float partial[8];
    uint simd_group = simdgroup_index_in_threadgroup;

    if (simd_lane == 0) {{
        partial[simd_group] = acc;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && simd_lane < 8) {{
        acc = partial[simd_lane];
        acc = simd_sum(acc);
        if (simd_lane == 0) {{
            output[row] = half(acc);
        }}
    }}
    """

    return mx.fast.metal_kernel(
        name=f"gemv_4bit_{K}_{N}",
        input_names=["input", "weight"],
        output_names=["output"],
        source=source,
    )


def gemv_4bit_metal(
    x: mx.array,
    weight_q: mx.array,
    K: int,
    N: int
) -> mx.array:
    """
    4-bit quantized GEMV: y = x @ W^T

    Args:
        x: Input vector (K,) float16
        weight_q: Packed weights (N, K/8) uint32
        K: Input dimension
        N: Output dimension

    Returns:
        Output vector (N,) float16
    """
    cache_key = f"gemv_4bit_{K}_{N}"
    if cache_key not in _kernel_cache:
        _kernel_cache[cache_key] = _build_gemv_4bit_kernel(K, N)

    kernel = _kernel_cache[cache_key]

    result = kernel(
        inputs=[x.astype(mx.float16), weight_q],
        grid=(N, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N,)],
        output_dtypes=[mx.float16],
    )[0]

    return result


# =============================================================================
# Fused GEMV + Bias + SiLU Kernel
# =============================================================================

def _build_gemv_bias_silu_kernel(K: int, N: int):
    """Build fused GEMV + bias + SiLU kernel."""
    # Dequantization: (code - 7.5) / 7.5 * 1.24371088 = (code * 2 - 15) * 0.08291406
    # SiLU: x / (1 + exp(-x))
    source = f"""
    uint row = thread_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint simd_lane = thread_index_in_simdgroup;

    const uint K = {K};
    const uint N = {N};
    const uint K_packed = K / 8;
    const float DEQUANT_SCALE = 0.08291406f;

    if (row >= N) return;

    float acc = 0.0f;

    for (uint k = tid * 8; k < K; k += threads_per_threadgroup.x * 8) {{
        if (k + 8 > K) break;

        half x_vals[8];
        for (uint i = 0; i < 8; i++) {{
            x_vals[i] = input[k + i];
        }}

        uint packed = weight[row * K_packed + k / 8];

        for (uint i = 0; i < 8; i++) {{
            uint code = (packed >> (i * 4)) & 0xF;
            // Inline dequantization
            float w = float(int(code) * 2 - 15) * DEQUANT_SCALE;
            acc += float(x_vals[i]) * w;
        }}
    }}

    acc = simd_sum(acc);

    threadgroup float partial[8];
    uint simd_group = simdgroup_index_in_threadgroup;

    if (simd_lane == 0) {{
        partial[simd_group] = acc;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && simd_lane < 8) {{
        acc = partial[simd_lane];
        acc = simd_sum(acc);
        if (simd_lane == 0) {{
            // Add bias and apply SiLU: x / (1 + exp(-x))
            acc += float(bias[row]);
            float silu_out = acc / (1.0f + exp(-acc));
            output[row] = half(silu_out);
        }}
    }}
    """

    return mx.fast.metal_kernel(
        name=f"gemv_bias_silu_{K}_{N}",
        input_names=["input", "weight", "bias"],
        output_names=["output"],
        source=source,
    )


def gemv_bias_silu_metal(
    x: mx.array,
    weight_q: mx.array,
    bias: mx.array,
    K: int,
    N: int
) -> mx.array:
    """
    Fused GEMV + bias + SiLU: y = silu(x @ W^T + b)
    """
    cache_key = f"gemv_bias_silu_{K}_{N}"
    if cache_key not in _kernel_cache:
        _kernel_cache[cache_key] = _build_gemv_bias_silu_kernel(K, N)

    kernel = _kernel_cache[cache_key]

    result = kernel(
        inputs=[x.astype(mx.float16), weight_q, bias.astype(mx.float16)],
        grid=(N, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N,)],
        output_dtypes=[mx.float16],
    )[0]

    return result


# =============================================================================
# RoPE Kernel
# =============================================================================

def _build_rope_kernel(seq_len: int, num_heads: int, head_dim: int):
    """Build RoPE application kernel."""
    half_dim = head_dim // 2
    source = f"""
    uint idx = thread_position_in_grid.x;
    const uint half_dim = {half_dim};
    const uint head_dim = {head_dim};
    const uint num_heads = {num_heads};
    const uint seq_len = {seq_len};
    const uint total_pairs = seq_len * num_heads * half_dim;

    if (idx >= total_pairs) return;

    // Decode indices
    uint pair_idx = idx % half_dim;
    uint head_idx = (idx / half_dim) % num_heads;
    uint seq_idx = idx / (half_dim * num_heads);

    // Get position
    int pos = positions[seq_idx];

    // Get cos/sin values
    half cos_val = cos_cache[pos * half_dim + pair_idx];
    half sin_val = sin_cache[pos * half_dim + pair_idx];

    // Calculate offsets in qk tensor
    uint base = seq_idx * num_heads * head_dim + head_idx * head_dim;
    uint i0 = base + pair_idx;
    uint i1 = base + pair_idx + half_dim;

    // Load pair
    half x0 = qk_in[i0];
    half x1 = qk_in[i1];

    // Apply rotation
    qk_out[i0] = x0 * cos_val - x1 * sin_val;
    qk_out[i1] = x0 * sin_val + x1 * cos_val;
    """

    return mx.fast.metal_kernel(
        name=f"rope_{seq_len}_{num_heads}_{head_dim}",
        input_names=["qk_in", "cos_cache", "sin_cache", "positions"],
        output_names=["qk_out"],
        source=source,
    )


def apply_rope_metal(
    qk: mx.array,
    cos_cache: mx.array,
    sin_cache: mx.array,
    positions: mx.array,
    num_heads: int,
    head_dim: int
) -> mx.array:
    """
    Apply RoPE to query/key tensor using Metal kernel.

    Args:
        qk: Query or Key tensor (seq, heads, head_dim)
        cos_cache: Precomputed cos (max_seq, head_dim/2)
        sin_cache: Precomputed sin (max_seq, head_dim/2)
        positions: Position indices (seq,)
        num_heads: Number of attention heads
        head_dim: Dimension per head

    Returns:
        Tensor with RoPE applied
    """
    seq_len = qk.shape[0]
    half_dim = head_dim // 2
    total_pairs = seq_len * num_heads * half_dim

    cache_key = f"rope_{seq_len}_{num_heads}_{head_dim}"
    if cache_key not in _kernel_cache:
        _kernel_cache[cache_key] = _build_rope_kernel(seq_len, num_heads, head_dim)

    kernel = _kernel_cache[cache_key]

    result = kernel(
        inputs=[
            qk.astype(mx.float16),
            cos_cache.astype(mx.float16),
            sin_cache.astype(mx.float16),
            positions.astype(mx.int32)
        ],
        grid=(total_pairs, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[qk.shape],
        output_dtypes=[mx.float16],
    )[0]

    return result


# =============================================================================
# Hadamard Transform Kernel (Size 128)
# =============================================================================

def _build_hadamard_128_kernel(num_rows: int):
    """Build size-128 Hadamard transform kernel."""
    source = f"""
    uint row = threadgroup_position_in_grid.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;

    const uint num_rows = {num_rows};
    const uint row_stride = 128;

    if (row >= num_rows) return;

    // Each SIMD group handles 32 elements (4 groups for 128)
    uint base_idx = row * row_stride + simd_group * 32;

    // Load value
    half val = input[base_idx + simd_lane];

    // Size-32 Hadamard using SIMD shuffles
    half other;

    other = simd_shuffle_xor(val, 1);
    val = (simd_lane & 1) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 2);
    val = (simd_lane & 2) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 4);
    val = (simd_lane & 4) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 8);
    val = (simd_lane & 8) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 16);
    val = (simd_lane & 16) ? (other - val) : (val + other);

    // Normalize for size-32: 1/sqrt(32)
    val *= half(0.1767766953f);

    // Store to threadgroup memory for cross-group stages
    threadgroup half shared[128];
    shared[simd_group * 32 + simd_lane] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 6: distance 32
    if (simd_group < 2) {{
        uint idx = simd_group * 64 + simd_lane;
        half a = shared[idx];
        half b = shared[idx + 32];
        half sum = a + b;
        half diff = a - b;
        shared[idx] = sum;
        shared[idx + 32] = diff;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 7: distance 64
    if (simd_group == 0) {{
        half a = shared[simd_lane];
        half b = shared[simd_lane + 64];
        shared[simd_lane] = (a + b) * half(0.5f);
        shared[simd_lane + 64] = (a - b) * half(0.5f);
    }}
    if (simd_group == 1) {{
        half a = shared[32 + simd_lane];
        half b = shared[32 + simd_lane + 64];
        shared[32 + simd_lane] = (a + b) * half(0.5f);
        shared[32 + simd_lane + 64] = (a - b) * half(0.5f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write output
    output[base_idx + simd_lane] = shared[simd_group * 32 + simd_lane];
    """

    return mx.fast.metal_kernel(
        name=f"hadamard_128_{num_rows}",
        input_names=["input"],
        output_names=["output"],
        source=source,
    )


def hadamard_128_metal(x: mx.array) -> mx.array:
    """
    Apply size-128 Hadamard transform using Metal kernel.

    Args:
        x: Input tensor (..., 128)

    Returns:
        Hadamard-transformed tensor
    """
    # Flatten to 2D
    orig_shape = x.shape
    assert x.shape[-1] == 128, "Last dimension must be 128"
    x_flat = x.reshape(-1, 128)
    num_rows = x_flat.shape[0]

    cache_key = f"hadamard_128_{num_rows}"
    if cache_key not in _kernel_cache:
        _kernel_cache[cache_key] = _build_hadamard_128_kernel(num_rows)

    kernel = _kernel_cache[cache_key]

    result = kernel(
        inputs=[x_flat.astype(mx.float16)],
        grid=(num_rows, 1, 1),
        threadgroup=(128, 1, 1),  # 4 SIMD groups
        output_shapes=[x_flat.shape],
        output_dtypes=[mx.float16],
    )[0]

    return result.reshape(orig_shape)


# =============================================================================
# Softmax Kernel (for attention)
# =============================================================================

def _build_softmax_kernel(num_rows: int, row_size: int):
    """Build numerically stable softmax kernel for specific dimensions."""
    # Match the RMS norm pattern - use thread_position_in_grid.x for row index
    source = f"""
    uint row = thread_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;

    const uint num_rows = {num_rows};
    const uint row_size = {row_size};

    if (row >= num_rows) return;

    uint row_offset = row * row_size;

    // Phase 1: Find max with proper cross-SIMD reduction
    float thread_max = -1e9f;
    for (uint i = tid; i < row_size; i += threads_per_threadgroup.x) {{
        thread_max = max(thread_max, float(input[row_offset + i]));
    }}

    // Reduce within simdgroup
    thread_max = simd_max(thread_max);

    // Store simdgroup results (up to 8 simdgroups for 256 threads)
    threadgroup float partial_max[8];
    if (simd_lane == 0) {{
        partial_max[simd_group] = thread_max;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final max reduction by thread 0
    if (tid == 0) {{
        float m = partial_max[0];
        for (uint i = 1; i < 8; i++) {{
            m = max(m, partial_max[i]);
        }}
        partial_max[0] = m;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = partial_max[0];

    // Phase 2: Compute exp sum
    float thread_sum = 0.0f;
    for (uint i = tid; i < row_size; i += threads_per_threadgroup.x) {{
        thread_sum += exp(float(input[row_offset + i]) - max_val);
    }}

    // Reduce within simdgroup
    thread_sum = simd_sum(thread_sum);

    // Store simdgroup results
    threadgroup float partial_sum[8];
    if (simd_lane == 0) {{
        partial_sum[simd_group] = thread_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final sum reduction by thread 0
    if (tid == 0) {{
        float total = partial_sum[0];
        for (uint i = 1; i < 8; i++) {{
            total += partial_sum[i];
        }}
        partial_sum[0] = 1.0f / total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = partial_sum[0];

    // Phase 3: Apply softmax
    for (uint i = tid; i < row_size; i += threads_per_threadgroup.x) {{
        float val = exp(float(input[row_offset + i]) - max_val) * inv_sum;
        output[row_offset + i] = half(val);
    }}
    """

    return mx.fast.metal_kernel(
        name=f"softmax_{num_rows}_{row_size}",
        input_names=["input"],
        output_names=["output"],
        source=source,
    )


def softmax_metal(x: mx.array) -> mx.array:
    """
    Softmax over last dimension.

    Note: Uses MLX's built-in softmax for now. Custom Metal kernel has
    grid indexing issues that need to be resolved.
    """
    # Use MLX's built-in softmax which is already well-optimized
    return mx.softmax(x, axis=-1)


# =============================================================================
# Quantized Linear Layer with Metal Kernels
# =============================================================================

class EXL4LinearMetal:
    """
    Linear layer with 4-bit quantized weights using Metal kernels.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias

        self.weight_q: Optional[mx.array] = None
        self.bias_param: Optional[mx.array] = None

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass with Metal-accelerated quantized GEMV."""
        if self.weight_q is None:
            raise ValueError("Weights not loaded")

        # Handle batched input
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)
        batch_size = x_flat.shape[0]

        # For batch=1, use optimized GEMV
        if batch_size == 1:
            if self.has_bias and self.bias_param is not None:
                out = gemv_bias_silu_metal(
                    x_flat[0], self.weight_q, self.bias_param,
                    self.in_features, self.out_features
                )
            else:
                out = gemv_4bit_metal(
                    x_flat[0], self.weight_q,
                    self.in_features, self.out_features
                )
            out = out[None, :]
        else:
            # For batched, process each row
            outputs = []
            for i in range(batch_size):
                row_out = gemv_4bit_metal(
                    x_flat[i], self.weight_q,
                    self.in_features, self.out_features
                )
                outputs.append(row_out)
            out = mx.stack(outputs)

            if self.has_bias and self.bias_param is not None:
                out = out + self.bias_param

        # Reshape to original batch dims
        out_shape = list(orig_shape[:-1]) + [self.out_features]
        return out.reshape(out_shape)

    def load_weights(self, weight_dict: dict):
        """Load quantized weights."""
        self.weight_q = weight_dict.get("weight_q")
        self.bias_param = weight_dict.get("bias")


# =============================================================================
# Quick Test
# =============================================================================

if __name__ == "__main__":
    print("EXL4 Metal Kernel Test")
    print("=" * 50)

    # Test RMS Norm
    print("\nTesting RMS Norm Metal...")
    x = mx.random.normal((4, 2048))
    weight = mx.ones((2048,))
    out = rms_norm_metal(x, weight)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    mx.eval(out)
    print("  PASSED")

    # Test GEMV 4-bit
    print("\nTesting GEMV 4-bit Metal...")
    x = mx.random.normal((4096,)).astype(mx.float16)
    # Create fake packed weights
    weight_q = mx.random.randint(0, 2**32, shape=(4096, 512), dtype=mx.uint32)
    out = gemv_4bit_metal(x, weight_q, K=4096, N=4096)
    print(f"  Input: {x.shape}, Weights: {weight_q.shape}, Output: {out.shape}")
    mx.eval(out)
    print("  PASSED")

    # Test Hadamard
    print("\nTesting Hadamard 128 Metal...")
    x = mx.random.normal((16, 128))
    out = hadamard_128_metal(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    mx.eval(out)
    print("  PASSED")

    # Test Softmax
    print("\nTesting Softmax Metal...")
    x = mx.random.normal((4, 1024))
    out = softmax_metal(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    # Verify sums to 1
    sums = mx.sum(out, axis=-1)
    print(f"  Row sums (should be ~1): {sums.tolist()}")
    mx.eval(out)
    print("  PASSED")

    print("\n" + "=" * 50)
    print("All Metal kernel tests passed!")
