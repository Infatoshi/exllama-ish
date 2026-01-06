// exllamav4 - Rotary Position Embedding (RoPE) kernels for Apple Silicon
// Implements RoPE for Llama, Qwen, and other transformer architectures
//
// RoPE encodes position information by rotating pairs of elements in the
// query and key vectors using sinusoidal functions of position.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "exl4_common.h"

using namespace metal;

// =============================================================================
// Configuration
// =============================================================================

constant uint ROPE_BLOCK_SIZE = 256;

// =============================================================================
// Precomputed sin/cos cache approach (fastest for inference)
// Cache is precomputed: cos_cache[pos, head_dim/2], sin_cache[pos, head_dim/2]
// =============================================================================

kernel void rope_cached(
    device half* qk [[buffer(0)]],           // Query or Key tensor (seq, heads, head_dim)
    device const half* cos_cache [[buffer(1)]],  // Cos cache (max_seq, head_dim/2)
    device const half* sin_cache [[buffer(2)]],  // Sin cache (max_seq, head_dim/2)
    device const int* positions [[buffer(3)]],   // Position indices (seq,)
    constant uint& seq_len [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& cache_stride [[buffer(7)]],   // Stride in cache (head_dim/2)
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint seq_idx = gid.x;
    uint head_idx = gid.y;

    if (seq_idx >= seq_len || head_idx >= num_heads) return;

    int pos = positions[seq_idx];
    uint half_dim = head_dim / 2;

    // Base offset for this head
    uint base_offset = seq_idx * num_heads * head_dim + head_idx * head_dim;

    // Process pairs of elements
    for (uint i = tid; i < half_dim; i += ROPE_BLOCK_SIZE) {
        // Load pair (x0, x1)
        half x0 = qk[base_offset + i];
        half x1 = qk[base_offset + i + half_dim];

        // Load precomputed sin/cos
        half cos_val = cos_cache[pos * cache_stride + i];
        half sin_val = sin_cache[pos * cache_stride + i];

        // Apply rotation:
        // y0 = x0 * cos - x1 * sin
        // y1 = x0 * sin + x1 * cos
        half y0 = x0 * cos_val - x1 * sin_val;
        half y1 = x0 * sin_val + x1 * cos_val;

        // Store result
        qk[base_offset + i] = y0;
        qk[base_offset + i + half_dim] = y1;
    }
}

// =============================================================================
// Dynamic RoPE (computes sin/cos on the fly)
// More flexible, supports arbitrary positions
// =============================================================================

kernel void rope_dynamic(
    device half* qk [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant float& theta_base [[buffer(5)]],  // Base for frequency computation (10000.0)
    constant float& scaling_factor [[buffer(6)]],  // For extended context
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint seq_idx = gid.x;
    uint head_idx = gid.y;

    if (seq_idx >= seq_len || head_idx >= num_heads) return;

    float pos = float(positions[seq_idx]) / scaling_factor;
    uint half_dim = head_dim / 2;
    uint base_offset = seq_idx * num_heads * head_dim + head_idx * head_dim;

    for (uint i = tid; i < half_dim; i += ROPE_BLOCK_SIZE) {
        // Compute frequency: theta_i = base^(-2i/d)
        float freq_exp = -2.0f * float(i) / float(head_dim);
        float inv_freq = pow(theta_base, freq_exp);

        // Compute angle
        float angle = pos * inv_freq;

        // Compute sin/cos
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        // Load pair
        float x0 = float(qk[base_offset + i]);
        float x1 = float(qk[base_offset + i + half_dim]);

        // Apply rotation
        float y0 = x0 * cos_val - x1 * sin_val;
        float y1 = x0 * sin_val + x1 * cos_val;

        qk[base_offset + i] = half(y0);
        qk[base_offset + i + half_dim] = half(y1);
    }
}

// =============================================================================
// NTK-aware RoPE (for extended context support)
// Uses neural tangent kernel scaling for better extrapolation
// =============================================================================

kernel void rope_ntk(
    device half* qk [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant float& theta_base [[buffer(5)]],
    constant float& alpha [[buffer(6)]],        // NTK alpha parameter
    constant float& beta [[buffer(7)]],         // NTK beta parameter (for dynamic NTK)
    constant uint& original_max_seq [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint seq_idx = gid.x;
    uint head_idx = gid.y;

    if (seq_idx >= seq_len || head_idx >= num_heads) return;

    float pos = float(positions[seq_idx]);
    uint half_dim = head_dim / 2;
    uint base_offset = seq_idx * num_heads * head_dim + head_idx * head_dim;

    // Dynamic NTK scaling based on sequence length
    float scale = 1.0f;
    if (pos > float(original_max_seq)) {
        scale = pow(alpha * (pos / float(original_max_seq) - 1.0f) + 1.0f, beta / float(head_dim));
    }

    float scaled_base = theta_base * scale;

    for (uint i = tid; i < half_dim; i += ROPE_BLOCK_SIZE) {
        float freq_exp = -2.0f * float(i) / float(head_dim);
        float inv_freq = pow(scaled_base, freq_exp);

        float angle = pos * inv_freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        float x0 = float(qk[base_offset + i]);
        float x1 = float(qk[base_offset + i + half_dim]);

        float y0 = x0 * cos_val - x1 * sin_val;
        float y1 = x0 * sin_val + x1 * cos_val;

        qk[base_offset + i] = half(y0);
        qk[base_offset + i + half_dim] = half(y1);
    }
}

// =============================================================================
// Interleaved RoPE (GPT-NeoX style)
// Elements are interleaved: [x0, x1, x2, x3, ...] -> rotate (x0,x1), (x2,x3), ...
// =============================================================================

kernel void rope_interleaved(
    device half* qk [[buffer(0)]],
    device const half* cos_cache [[buffer(1)]],
    device const half* sin_cache [[buffer(2)]],
    device const int* positions [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& cache_stride [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint seq_idx = gid.x;
    uint head_idx = gid.y;

    if (seq_idx >= seq_len || head_idx >= num_heads) return;

    int pos = positions[seq_idx];
    uint num_pairs = head_dim / 2;
    uint base_offset = seq_idx * num_heads * head_dim + head_idx * head_dim;

    // Process interleaved pairs
    for (uint i = tid; i < num_pairs; i += ROPE_BLOCK_SIZE) {
        uint idx = i * 2;  // Interleaved: pairs at (0,1), (2,3), (4,5), ...

        half x0 = qk[base_offset + idx];
        half x1 = qk[base_offset + idx + 1];

        half cos_val = cos_cache[pos * cache_stride + i];
        half sin_val = sin_cache[pos * cache_stride + i];

        half y0 = x0 * cos_val - x1 * sin_val;
        half y1 = x0 * sin_val + x1 * cos_val;

        qk[base_offset + idx] = y0;
        qk[base_offset + idx + 1] = y1;
    }
}

// =============================================================================
// YaRN RoPE (Yet another RoPE extension)
// Combines linear interpolation and NTK for better extrapolation
// =============================================================================

kernel void rope_yarn(
    device half* qk [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant float& theta_base [[buffer(5)]],
    constant float& scale [[buffer(6)]],        // Linear interpolation scale
    constant float& attn_factor [[buffer(7)]],  // Attention scaling factor
    constant float& beta_fast [[buffer(8)]],    // Fast frequency boundary
    constant float& beta_slow [[buffer(9)]],    // Slow frequency boundary
    constant uint& original_max_seq [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint seq_idx = gid.x;
    uint head_idx = gid.y;

    if (seq_idx >= seq_len || head_idx >= num_heads) return;

    float pos = float(positions[seq_idx]);
    uint half_dim = head_dim / 2;
    uint base_offset = seq_idx * num_heads * head_dim + head_idx * head_dim;

    float low = max(floor(beta_fast), 1.0f);
    float high = min(ceil(beta_slow * float(head_dim)), float(half_dim) - 1.0f);

    for (uint i = tid; i < half_dim; i += ROPE_BLOCK_SIZE) {
        // Compute frequency
        float freq_exp = -2.0f * float(i) / float(head_dim);
        float inv_freq = pow(theta_base, freq_exp);

        // YaRN frequency scaling
        float freq_scale;
        if (float(i) < low) {
            // High frequency: linear interpolation
            freq_scale = 1.0f / scale;
        } else if (float(i) > high) {
            // Low frequency: no scaling
            freq_scale = 1.0f;
        } else {
            // Smooth transition
            float smooth = (float(i) - low) / (high - low);
            freq_scale = (1.0f - smooth) / scale + smooth;
        }

        float scaled_inv_freq = inv_freq * freq_scale;
        float angle = pos * scaled_inv_freq;

        float cos_val = cos(angle);
        float sin_val = sin(angle);

        float x0 = float(qk[base_offset + i]);
        float x1 = float(qk[base_offset + i + half_dim]);

        float y0 = x0 * cos_val - x1 * sin_val;
        float y1 = x0 * sin_val + x1 * cos_val;

        qk[base_offset + i] = half(y0);
        qk[base_offset + i + half_dim] = half(y1);
    }
}

// =============================================================================
// Fused QK RoPE (apply RoPE to both Q and K simultaneously)
// Reduces memory bandwidth for attention computation
// =============================================================================

kernel void rope_qk_fused(
    device half* Q [[buffer(0)]],
    device half* K [[buffer(1)]],
    device const half* cos_cache [[buffer(2)]],
    device const half* sin_cache [[buffer(3)]],
    device const int* positions [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& num_q_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant uint& cache_stride [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint seq_idx = gid.x;
    uint head_idx = gid.y;

    if (seq_idx >= seq_len) return;

    int pos = positions[seq_idx];
    uint half_dim = head_dim / 2;

    // Apply to Q heads
    if (head_idx < num_q_heads) {
        uint q_offset = seq_idx * num_q_heads * head_dim + head_idx * head_dim;

        for (uint i = tid; i < half_dim; i += ROPE_BLOCK_SIZE) {
            half x0 = Q[q_offset + i];
            half x1 = Q[q_offset + i + half_dim];

            half cos_val = cos_cache[pos * cache_stride + i];
            half sin_val = sin_cache[pos * cache_stride + i];

            Q[q_offset + i] = x0 * cos_val - x1 * sin_val;
            Q[q_offset + i + half_dim] = x0 * sin_val + x1 * cos_val;
        }
    }

    // Apply to K heads (GQA may have fewer K heads)
    if (head_idx < num_kv_heads) {
        uint k_offset = seq_idx * num_kv_heads * head_dim + head_idx * head_dim;

        for (uint i = tid; i < half_dim; i += ROPE_BLOCK_SIZE) {
            half x0 = K[k_offset + i];
            half x1 = K[k_offset + i + half_dim];

            half cos_val = cos_cache[pos * cache_stride + i];
            half sin_val = sin_cache[pos * cache_stride + i];

            K[k_offset + i] = x0 * cos_val - x1 * sin_val;
            K[k_offset + i + half_dim] = x0 * sin_val + x1 * cos_val;
        }
    }
}

// =============================================================================
// Precompute sin/cos cache (call once at model load)
// =============================================================================

kernel void rope_precompute_cache(
    device half* cos_cache [[buffer(0)]],  // Output (max_seq, head_dim/2)
    device half* sin_cache [[buffer(1)]],
    constant uint& max_seq_len [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant float& theta_base [[buffer(4)]],
    constant float& scaling_factor [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint pos = gid.x;
    uint dim = gid.y;

    if (pos >= max_seq_len || dim >= head_dim / 2) return;

    float scaled_pos = float(pos) / scaling_factor;

    // Compute inverse frequency
    float freq_exp = -2.0f * float(dim) / float(head_dim);
    float inv_freq = pow(theta_base, freq_exp);

    // Compute angle
    float angle = scaled_pos * inv_freq;

    // Store sin/cos
    uint idx = pos * (head_dim / 2) + dim;
    cos_cache[idx] = half(cos(angle));
    sin_cache[idx] = half(sin(angle));
}
