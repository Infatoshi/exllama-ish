// exllamav4 - Normalization kernels for Apple Silicon
// RMSNorm and LayerNorm implementations for Llama/GPT-style models

#include <metal_stdlib>
#include <metal_simdgroup>
#include "exl4_common.h"

using namespace metal;

// =============================================================================
// Configuration
// =============================================================================

constant uint NORM_BLOCK_SIZE = 256;  // Threads per threadgroup
constant uint MAX_HIDDEN_SIZE = 8192; // Max hidden size for threadgroup memory

// =============================================================================
// RMSNorm: x / sqrt(mean(x^2) + eps) * weight
// Standard normalization for Llama-style models
// =============================================================================

kernel void rms_norm(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    constant uint& hidden_size [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup processes one row
    uint row = gid.x;
    uint row_offset = row * hidden_size;

    // Compute sum of squares using parallel reduction
    float sum_sq = 0.0f;

    // Each thread accumulates its portion
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(input[row_offset + i]);
        sum_sq += val * val;
    }

    // SIMD reduction within each SIMD group
    sum_sq = simd_sum(sum_sq);

    // Store SIMD group partial sums
    threadgroup float partial_sums[8];
    if (simd_lane == 0) {
        partial_sums[simd_group] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first SIMD group
    if (simd_group == 0 && simd_lane < 8) {
        sum_sq = partial_sums[simd_lane];
        sum_sq = simd_sum(sum_sq);

        if (simd_lane == 0) {
            // Compute RMS scale
            float rms = sqrt(sum_sq / float(hidden_size) + eps);
            partial_sums[0] = 1.0f / rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial_sums[0];

    // Apply normalization and weight
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(input[row_offset + i]);
        float w = float(weight[i]);
        output[row_offset + i] = half(val * inv_rms * w);
    }
}

// =============================================================================
// Fused RMSNorm + Residual Add
// output = rms_norm(input + residual) * weight
// Commonly used in transformer decoder layers
// =============================================================================

kernel void rms_norm_residual(
    device const half* input [[buffer(0)]],
    device const half* residual [[buffer(1)]],
    device half* output [[buffer(2)]],
    device half* residual_out [[buffer(3)]],  // Updated residual for next layer
    device const half* weight [[buffer(4)]],
    constant uint& hidden_size [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint row_offset = row * hidden_size;

    // Threadgroup memory for combined values
    threadgroup half combined[MAX_HIDDEN_SIZE];

    // First pass: add residual and compute sum of squares
    float sum_sq = 0.0f;

    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(input[row_offset + i]) + float(residual[row_offset + i]);
        combined[i] = half(val);
        residual_out[row_offset + i] = half(val);  // Save for next layer
        sum_sq += val * val;
    }

    // SIMD reduction
    sum_sq = simd_sum(sum_sq);

    threadgroup float partial_sums[8];
    if (simd_lane == 0) {
        partial_sums[simd_group] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && simd_lane < 8) {
        sum_sq = partial_sums[simd_lane];
        sum_sq = simd_sum(sum_sq);

        if (simd_lane == 0) {
            float rms = sqrt(sum_sq / float(hidden_size) + eps);
            partial_sums[0] = 1.0f / rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial_sums[0];

    // Second pass: apply normalization
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(combined[i]);
        float w = float(weight[i]);
        output[row_offset + i] = half(val * inv_rms * w);
    }
}

// =============================================================================
// LayerNorm: (x - mean) / sqrt(var + eps) * weight + bias
// Used in GPT-style models and some attention implementations
// =============================================================================

kernel void layer_norm(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint row_offset = row * hidden_size;

    // First pass: compute mean
    float sum = 0.0f;
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        sum += float(input[row_offset + i]);
    }

    sum = simd_sum(sum);

    threadgroup float partial[8];
    if (simd_lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && simd_lane < 8) {
        sum = partial[simd_lane];
        sum = simd_sum(sum);
        if (simd_lane == 0) {
            partial[0] = sum / float(hidden_size);  // mean
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = partial[0];

    // Second pass: compute variance
    float var_sum = 0.0f;
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float diff = float(input[row_offset + i]) - mean;
        var_sum += diff * diff;
    }

    var_sum = simd_sum(var_sum);

    if (simd_lane == 0) {
        partial[simd_group] = var_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && simd_lane < 8) {
        var_sum = partial[simd_lane];
        var_sum = simd_sum(var_sum);
        if (simd_lane == 0) {
            float variance = var_sum / float(hidden_size);
            partial[0] = 1.0f / sqrt(variance + eps);  // inv_std
            partial[1] = mean;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_std = partial[0];
    mean = partial[1];

    // Third pass: apply normalization with weight and bias
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(input[row_offset + i]);
        float w = float(weight[i]);
        float b = bias != nullptr ? float(bias[i]) : 0.0f;
        output[row_offset + i] = half((val - mean) * inv_std * w + b);
    }
}

// =============================================================================
// Fast RMSNorm for small hidden sizes (uses vector loads)
// Optimized for hidden_size <= 4096
// =============================================================================

kernel void rms_norm_small(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    constant uint& hidden_size [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // One SIMD group per row
    uint row = gid / SIMD_SIZE;
    uint row_offset = row * hidden_size;

    // Each lane processes multiple elements
    float sum_sq = 0.0f;
    uint elements_per_lane = hidden_size / SIMD_SIZE;

    for (uint i = 0; i < elements_per_lane; i++) {
        uint idx = simd_lane + i * SIMD_SIZE;
        if (idx < hidden_size) {
            float val = float(input[row_offset + idx]);
            sum_sq += val * val;
        }
    }

    // SIMD reduction
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(hidden_size) + eps);

    // Apply normalization
    for (uint i = 0; i < elements_per_lane; i++) {
        uint idx = simd_lane + i * SIMD_SIZE;
        if (idx < hidden_size) {
            float val = float(input[row_offset + idx]);
            float w = float(weight[idx]);
            output[row_offset + idx] = half(val * inv_rms * w);
        }
    }
}

// =============================================================================
// Fused RMSNorm + SiLU activation (for MLP gate projection)
// output = silu(rms_norm(input) * weight)
// =============================================================================

kernel void rms_norm_silu(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    constant uint& hidden_size [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint row_offset = row * hidden_size;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(input[row_offset + i]);
        sum_sq += val * val;
    }

    sum_sq = simd_sum(sum_sq);

    threadgroup float partial_sums[8];
    if (simd_lane == 0) {
        partial_sums[simd_group] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && simd_lane < 8) {
        sum_sq = partial_sums[simd_lane];
        sum_sq = simd_sum(sum_sq);
        if (simd_lane == 0) {
            float rms = sqrt(sum_sq / float(hidden_size) + eps);
            partial_sums[0] = 1.0f / rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial_sums[0];

    // Apply normalization + SiLU
    for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
        float val = float(input[row_offset + i]);
        float w = float(weight[i]);
        float normalized = val * inv_rms * w;
        // SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        output[row_offset + i] = half(silu(normalized));
    }
}

// =============================================================================
// Batch RMSNorm for multiple rows (prefill optimization)
// =============================================================================

kernel void rms_norm_batch(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    constant uint& batch_size [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_size [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Process multiple rows per threadgroup for better utilization
    for (uint row = gid.x; row < batch_size; row += grid_size.x) {
        uint row_offset = row * hidden_size;

        float sum_sq = 0.0f;
        for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
            float val = float(input[row_offset + i]);
            sum_sq += val * val;
        }

        sum_sq = simd_sum(sum_sq);

        threadgroup float partial_sums[8];
        if (simd_lane == 0) {
            partial_sums[simd_group] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group == 0 && simd_lane < 8) {
            sum_sq = partial_sums[simd_lane];
            sum_sq = simd_sum(sum_sq);
            if (simd_lane == 0) {
                float rms = sqrt(sum_sq / float(hidden_size) + eps);
                partial_sums[0] = 1.0f / rms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = partial_sums[0];

        for (uint i = tid; i < hidden_size; i += NORM_BLOCK_SIZE) {
            float val = float(input[row_offset + i]);
            float w = float(weight[i]);
            output[row_offset + i] = half(val * inv_rms * w);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
