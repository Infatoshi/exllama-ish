"""
exllamav4 - MLX Operations for EXL4 Quantized Inference
Apple Silicon port of exllamav3

This module provides MLX-compatible operations using custom Metal kernels
for efficient quantized inference on Apple Silicon.
"""

import mlx.core as mx
from pathlib import Path
import math
from typing import Optional, Tuple

# Path to Metal shader source files
METAL_PATH = Path(__file__).parent.parent / "metal"

# EXL4 Constants
CODEBOOK_SCALE = 1.24371088


def load_metal_kernel(name: str) -> str:
    """Load Metal shader source code."""
    shader_path = METAL_PATH / f"{name}.metal"
    if not shader_path.exists():
        raise FileNotFoundError(f"Metal shader not found: {shader_path}")
    return shader_path.read_text()


# =============================================================================
# Quantization/Dequantization
# =============================================================================

def pack_4bit(weights: mx.array) -> mx.array:
    """
    Pack float16 weights into 4-bit quantized format.

    Args:
        weights: Float16 weights (N, K)

    Returns:
        Packed uint32 weights (N, K/8)
    """
    # Quantize to 4-bit codes (0-15)
    # Scale to [-1, 1] range then map to [0, 15]
    scaled = weights / CODEBOOK_SCALE
    codes = mx.clip(mx.round((scaled + 1.0) * 7.5), 0, 15).astype(mx.uint8)

    # Pack 8 x 4-bit values into uint32
    N, K = weights.shape
    codes = codes.reshape(N, K // 8, 8)

    packed = mx.zeros((N, K // 8), dtype=mx.uint32)
    for i in range(8):
        packed = packed | (codes[:, :, i].astype(mx.uint32) << (i * 4))

    return packed


def dequantize_4bit(packed: mx.array, K: int) -> mx.array:
    """
    Dequantize 4-bit packed weights to float16.

    Args:
        packed: Packed uint32 weights (N, K/8)
        K: Original K dimension

    Returns:
        Dequantized float16 weights (N, K)
    """
    N = packed.shape[0]

    # Extract all 8 x 4-bit values at once
    parts = []
    for i in range(8):
        codes = (packed >> (i * 4)) & 0xF
        centered = (codes.astype(mx.float32) - 7.5) / 7.5
        dequant = (centered * CODEBOOK_SCALE).astype(mx.float16)
        parts.append(dequant)

    # Stack and reshape to interleave values correctly
    # Each packed uint32 contains 8 consecutive values
    stacked = mx.stack(parts, axis=-1)  # (N, K/8, 8)
    result = stacked.reshape(N, K)

    return result


# =============================================================================
# RMS Normalization
# =============================================================================

def rms_norm(
    x: mx.array,
    weight: mx.array,
    eps: float = 1e-6
) -> mx.array:
    """
    RMS Normalization: x / sqrt(mean(x^2) + eps) * weight

    Args:
        x: Input tensor (..., hidden_size)
        weight: Learnable scale parameter (hidden_size,)
        eps: Small constant for numerical stability

    Returns:
        Normalized tensor
    """
    # Compute RMS
    rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    # Normalize and scale
    return (x / rms) * weight


def rms_norm_residual(
    x: mx.array,
    residual: mx.array,
    weight: mx.array,
    eps: float = 1e-6
) -> Tuple[mx.array, mx.array]:
    """
    Fused RMS Normalization with residual connection.

    output = rms_norm(x + residual) * weight

    Args:
        x: Input tensor
        residual: Residual tensor
        weight: Learnable scale parameter
        eps: Small constant for numerical stability

    Returns:
        Tuple of (normalized output, updated residual for next layer)
    """
    hidden = x + residual
    rms = mx.sqrt(mx.mean(hidden * hidden, axis=-1, keepdims=True) + eps)
    normalized = (hidden / rms) * weight
    return normalized, hidden


# =============================================================================
# Hadamard Transform
# =============================================================================

def hadamard_transform(x: mx.array, dim: int = -1) -> mx.array:
    """
    Fast Walsh-Hadamard Transform using MLX operations.

    The Hadamard transform is used for incoherence processing in QTIP/EXL3
    quantization. It decorrelates weight matrices before quantization.

    Args:
        x: Input tensor
        dim: Dimension to transform (must be power of 2)

    Returns:
        Hadamard-transformed tensor
    """
    # Handle negative dim
    if dim < 0:
        dim = len(x.shape) + dim

    n = x.shape[dim]
    assert n > 0 and (n & (n - 1)) == 0, f"Dimension must be power of 2, got {n}"

    num_stages = int(math.log2(n))
    result = x

    # Perform Hadamard transform using iterative butterfly operations
    for stage in range(num_stages):
        step = 1 << stage

        # Move the target dimension to the end for easier manipulation
        perm = list(range(len(result.shape)))
        perm.remove(dim)
        perm.append(dim)
        result = result.transpose(perm)

        # Reshape for butterfly: (..., n) -> (..., n/2, 2)
        orig_shape = result.shape[:-1]
        result = result.reshape(*orig_shape, n // 2, 2)

        # Butterfly operation: (a, b) -> (a + b, a - b)
        a = result[..., 0]
        b = result[..., 1]
        result = mx.stack([a + b, a - b], axis=-1)

        # Reshape back
        result = result.reshape(*orig_shape, n)

        # Move dimension back
        inv_perm = [0] * len(perm)
        for i, p in enumerate(perm):
            inv_perm[p] = i
        result = result.transpose(inv_perm)

    # Normalize
    result = result / math.sqrt(n)
    return result


# =============================================================================
# Rotary Position Embedding (RoPE)
# =============================================================================

def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta_base: float = 10000.0,
    scaling_factor: float = 1.0
) -> Tuple[mx.array, mx.array]:
    """
    Precompute sin/cos cache for RoPE.

    Args:
        max_seq_len: Maximum sequence length
        head_dim: Dimension of each attention head
        theta_base: Base for frequency computation
        scaling_factor: Scaling factor for extended context

    Returns:
        Tuple of (cos_cache, sin_cache) each of shape (max_seq_len, head_dim/2)
    """
    half_dim = head_dim // 2

    # Compute inverse frequencies
    freq_exp = -2.0 * mx.arange(0, half_dim, dtype=mx.float32) / head_dim
    inv_freq = mx.power(theta_base, freq_exp)

    # Compute positions
    positions = mx.arange(0, max_seq_len, dtype=mx.float32) / scaling_factor

    # Compute angles: outer product of positions and inv_freq
    angles = positions[:, None] * inv_freq[None, :]

    cos_cache = mx.cos(angles).astype(mx.float16)
    sin_cache = mx.sin(angles).astype(mx.float16)

    return cos_cache, sin_cache


def apply_rope(
    x: mx.array,
    cos_cache: mx.array,
    sin_cache: mx.array,
    positions: mx.array
) -> mx.array:
    """
    Apply Rotary Position Embedding to input tensor.

    Args:
        x: Input tensor (batch, seq, heads, head_dim)
        cos_cache: Precomputed cos values (max_seq, head_dim/2)
        sin_cache: Precomputed sin values (max_seq, head_dim/2)
        positions: Position indices (batch, seq) or (seq,)

    Returns:
        Tensor with RoPE applied
    """
    head_dim = x.shape[-1]
    half_dim = head_dim // 2

    # Split into first and second halves
    x0 = x[..., :half_dim]
    x1 = x[..., half_dim:]

    # Handle both batched and unbatched positions
    if len(positions.shape) == 1:
        positions = positions[None, :]  # Add batch dim

    # Gather cos/sin for positions
    # positions is (batch, seq), we need to flatten and gather
    batch_size, seq_len = positions.shape
    flat_positions = positions.reshape(-1)

    cos_vals = cos_cache[flat_positions]  # (batch*seq, head_dim/2)
    sin_vals = sin_cache[flat_positions]

    # Reshape to (batch, seq, head_dim/2)
    cos_vals = cos_vals.reshape(batch_size, seq_len, half_dim)
    sin_vals = sin_vals.reshape(batch_size, seq_len, half_dim)

    # Expand for heads dimension: (batch, seq, 1, head_dim/2)
    cos_vals = mx.expand_dims(cos_vals, axis=2)
    sin_vals = mx.expand_dims(sin_vals, axis=2)

    # Apply rotation
    y0 = x0 * cos_vals - x1 * sin_vals
    y1 = x0 * sin_vals + x1 * cos_vals

    return mx.concatenate([y0, y1], axis=-1)


# =============================================================================
# Quantized Linear Layer
# =============================================================================

class EXL4Linear:
    """
    Linear layer with EXL4 4-bit quantized weights.

    Supports on-the-fly dequantization for memory-efficient inference.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 128
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.group_size = group_size

        # Quantized weights will be loaded
        self.weight_q: Optional[mx.array] = None  # (out_features, in_features/8) uint32
        self.scales: Optional[mx.array] = None    # (out_features, num_groups) float16
        self.bias_param: Optional[mx.array] = None

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass with quantized weights."""
        if self.weight_q is None:
            raise ValueError("Weights not loaded")

        # Dequantize weights on the fly
        weight = dequantize_4bit(self.weight_q, self.in_features)

        # Apply group scales if present
        if self.scales is not None:
            num_groups = self.scales.shape[1]
            group_size = self.in_features // num_groups

            # Expand scales to full weight shape
            scales_expanded = self.scales[:, :, None].repeat(group_size, axis=2)
            scales_expanded = scales_expanded.reshape(self.out_features, self.in_features)
            weight = weight * scales_expanded

        # Matrix multiply
        out = x @ weight.T

        # Add bias
        if self.has_bias and self.bias_param is not None:
            out = out + self.bias_param

        return out

    def load_weights(self, weight_dict: dict):
        """Load quantized weights from dictionary."""
        self.weight_q = weight_dict.get("weight_q")
        self.scales = weight_dict.get("scales")
        self.bias_param = weight_dict.get("bias")


# =============================================================================
# Attention
# =============================================================================

def scaled_dot_product_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    mask: Optional[mx.array] = None,
    scale: Optional[float] = None,
    is_causal: bool = False
) -> mx.array:
    """
    Scaled dot-product attention.

    Args:
        query: (batch, seq_q, heads, head_dim)
        key: (batch, seq_kv, heads, head_dim)
        value: (batch, seq_kv, heads, head_dim)
        mask: Optional attention mask
        scale: Optional scale factor (default: 1/sqrt(head_dim))
        is_causal: Whether to apply causal masking

    Returns:
        Attention output (batch, seq_q, heads, head_dim)
    """
    head_dim = query.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Compute attention scores: Q @ K^T
    # (batch, seq_q, heads, head_dim) @ (batch, seq_kv, heads, head_dim)^T
    # -> (batch, heads, seq_q, seq_kv)
    query = query.transpose(0, 2, 1, 3)  # (batch, heads, seq_q, head_dim)
    key = key.transpose(0, 2, 1, 3)      # (batch, heads, seq_kv, head_dim)
    value = value.transpose(0, 2, 1, 3)  # (batch, heads, seq_kv, head_dim)

    scores = (query @ key.transpose(0, 1, 3, 2)) * scale

    # Apply causal mask
    if is_causal:
        seq_q = scores.shape[2]
        seq_kv = scores.shape[3]
        causal_mask = mx.triu(mx.full((seq_q, seq_kv), -1e9), k=1)
        scores = scores + causal_mask

    # Apply custom mask
    if mask is not None:
        scores = scores + mask

    # Softmax
    attn_weights = mx.softmax(scores, axis=-1)

    # Apply attention to values
    out = attn_weights @ value  # (batch, heads, seq_q, head_dim)

    # Transpose back
    out = out.transpose(0, 2, 1, 3)  # (batch, seq_q, heads, head_dim)

    return out


# =============================================================================
# KV Cache
# =============================================================================

class KVCache:
    """
    Key-Value cache for efficient autoregressive generation.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int
    ):
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        # Allocate cache
        self.k_cache = mx.zeros(
            (max_batch_size, max_seq_len, num_kv_heads, head_dim),
            dtype=mx.float16
        )
        self.v_cache = mx.zeros(
            (max_batch_size, max_seq_len, num_kv_heads, head_dim),
            dtype=mx.float16
        )

        self.seq_len = 0

    def update(
        self,
        key: mx.array,
        value: mx.array,
        positions: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """
        Update cache with new key/value and return full cache.

        Args:
            key: New keys (batch, seq, heads, head_dim)
            value: New values (batch, seq, heads, head_dim)
            positions: Position indices (batch, seq)

        Returns:
            Tuple of (all_keys, all_values) up to current position
        """
        batch_size = key.shape[0]
        new_seq_len = key.shape[1]

        # For simple sequential generation, concatenate to cache
        if self.seq_len == 0:
            # First update - initialize cache
            self.k_cache = mx.zeros(
                (batch_size, self.max_seq_len, self.num_kv_heads, self.head_dim),
                dtype=mx.float16
            )
            self.v_cache = mx.zeros(
                (batch_size, self.max_seq_len, self.num_kv_heads, self.head_dim),
                dtype=mx.float16
            )

        # Update sequence length
        start_pos = int(mx.min(positions))
        end_pos = int(mx.max(positions)) + 1
        self.seq_len = max(self.seq_len, end_pos)

        # Simple case: sequential positions starting from start_pos
        # Use slice assignment through concatenation
        k_before = self.k_cache[:batch_size, :start_pos]
        k_after = self.k_cache[:batch_size, end_pos:self.max_seq_len]
        self.k_cache = mx.concatenate([k_before, key, k_after], axis=1)
        self.k_cache = self.k_cache[:, :self.max_seq_len]  # Ensure size

        v_before = self.v_cache[:batch_size, :start_pos]
        v_after = self.v_cache[:batch_size, end_pos:self.max_seq_len]
        self.v_cache = mx.concatenate([v_before, value, v_after], axis=1)
        self.v_cache = self.v_cache[:, :self.max_seq_len]

        # Return full cache up to current length
        return self.k_cache[:batch_size, :self.seq_len], self.v_cache[:batch_size, :self.seq_len]

    def reset(self):
        """Reset cache for new generation."""
        self.seq_len = 0


# =============================================================================
# Model Loading
# =============================================================================

def load_exl4_weights(path: str) -> dict:
    """
    Load EXL4-quantized weights from safetensors file.

    Args:
        path: Path to safetensors file or directory

    Returns:
        Dictionary of weight tensors
    """
    from pathlib import Path

    path = Path(path)
    weights = {}

    if path.is_file() and path.suffix == ".safetensors":
        weights = mx.load(str(path))
    elif path.is_dir():
        for f in path.glob("*.safetensors"):
            weights.update(mx.load(str(f)))

    return weights


# =============================================================================
# Quick Test
# =============================================================================

if __name__ == "__main__":
    print("EXL4 Operations Test")
    print("=" * 50)

    # Test RMS norm
    x = mx.random.normal((2, 128))
    weight = mx.ones((128,))
    out = rms_norm(x, weight)
    print(f"RMS Norm: input {x.shape} -> output {out.shape}")

    # Test RoPE cache
    cos_cache, sin_cache = precompute_rope_cache(2048, 64)
    print(f"RoPE Cache: cos {cos_cache.shape}, sin {sin_cache.shape}")

    # Test attention
    batch, seq, heads, dim = 1, 16, 8, 64
    q = mx.random.normal((batch, seq, heads, dim))
    k = mx.random.normal((batch, seq, heads, dim))
    v = mx.random.normal((batch, seq, heads, dim))

    out = scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"Attention: Q {q.shape} -> output {out.shape}")

    # Test 4-bit quantization roundtrip
    weights = mx.random.normal((256, 512)) * 0.1
    packed = pack_4bit(weights.astype(mx.float16))
    unpacked = dequantize_4bit(packed, 512)
    error = mx.mean(mx.abs(weights.astype(mx.float16) - unpacked))
    print(f"4-bit Quantization: MSE = {float(error):.6f}")

    print("\nMetal kernels location:", METAL_PATH)
    print("Available shaders:")
    for f in sorted(METAL_PATH.glob("*.metal")):
        print(f"  - {f.name}")
