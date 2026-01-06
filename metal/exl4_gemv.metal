// exllamav4 - Quantized GEMV kernel for Apple Silicon
// Port of exl3_gemv.cu using Metal simdgroup_matrix
//
// This kernel performs matrix-vector multiplication with on-the-fly
// dequantization of 4-bit quantized weights. Optimized for single-token
// inference (batch size = 1) which is the common case for LLM generation.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
#include "exl4_common.h"

using namespace metal;

// =============================================================================
// Configuration
// =============================================================================

// Block dimensions for GEMV
constant uint GEMV_BLOCK_SIZE = 256;      // Threads per threadgroup
constant uint GEMV_ROWS_PER_BLOCK = 4;    // Output rows per block
constant uint GEMV_K_UNROLL = 8;          // K dimension unroll factor

// =============================================================================
// Helper: Dequantize packed 4-bit weights
// =============================================================================

// Dequantize 8 x 4-bit values from a uint32
inline void dequant_8x4bit(uint packed, thread half* out) {
    out[0] = dequant_4bit((packed >> 0) & 0xF);
    out[1] = dequant_4bit((packed >> 4) & 0xF);
    out[2] = dequant_4bit((packed >> 8) & 0xF);
    out[3] = dequant_4bit((packed >> 12) & 0xF);
    out[4] = dequant_4bit((packed >> 16) & 0xF);
    out[5] = dequant_4bit((packed >> 20) & 0xF);
    out[6] = dequant_4bit((packed >> 24) & 0xF);
    out[7] = dequant_4bit((packed >> 28) & 0xF);
}

// Dequantize 4 x 4-bit values from a uint16
inline half4 dequant_4x4bit(ushort packed) {
    return half4(
        dequant_4bit((packed >> 0) & 0xF),
        dequant_4bit((packed >> 4) & 0xF),
        dequant_4bit((packed >> 8) & 0xF),
        dequant_4bit((packed >> 12) & 0xF)
    );
}

// =============================================================================
// Main GEMV Kernel: y = x @ W^T where W is 4-bit quantized
// Optimized for batch size = 1 (single token inference)
//
// Input:  x (1, K) float16
// Weight: W (N, K/8) uint32, packed 4-bit
// Output: y (1, N) float16
// =============================================================================

kernel void exl4_gemv_4bit(
    device const half* x [[buffer(0)]],           // Input vector (K,)
    device const uint* W [[buffer(1)]],           // Quantized weights (N, K/8)
    device half* y [[buffer(2)]],                 // Output vector (N,)
    device const half* scales [[buffer(3)]],      // Per-group scales (N, num_groups)
    constant uint& K [[buffer(4)]],               // Input dimension
    constant uint& N [[buffer(5)]],               // Output dimension
    constant uint& group_size [[buffer(6)]],      // Quantization group size (default 128)
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup computes GEMV_ROWS_PER_BLOCK output elements
    uint row_base = gid.x * GEMV_ROWS_PER_BLOCK;

    // Shared memory for input vector tile
    threadgroup half x_shared[1024];  // Up to 1024 elements cached

    // Accumulators for each output row this thread handles
    float acc[GEMV_ROWS_PER_BLOCK] = {0.0f};

    // Number of packed uint32s per row
    uint K_packed = K / 8;

    // Process K dimension in tiles
    for (uint k_tile = 0; k_tile < K; k_tile += 1024) {
        // Cooperatively load input tile to shared memory
        uint k_remain = min(1024u, K - k_tile);
        for (uint i = tid; i < k_remain; i += GEMV_BLOCK_SIZE) {
            x_shared[i] = x[k_tile + i];
        }
        sync_threadgroup();

        // Each thread processes a subset of the K dimension
        uint k_per_thread = k_remain / GEMV_BLOCK_SIZE;
        uint k_start = tid * k_per_thread;

        // Process 8 elements at a time (one packed uint32)
        for (uint k = k_start; k < k_start + k_per_thread; k += 8) {
            if (k + 8 > k_remain) break;

            // Load 8 input values
            half x_vals[8];
            for (uint i = 0; i < 8; i++) {
                x_vals[i] = x_shared[k + i];
            }

            // Process each output row
            for (uint r = 0; r < GEMV_ROWS_PER_BLOCK; r++) {
                uint row = row_base + r;
                if (row >= N) continue;

                // Load packed weights
                uint w_offset = row * K_packed + (k_tile + k) / 8;
                uint packed = W[w_offset];

                // Dequantize
                half w_vals[8];
                dequant_8x4bit(packed, w_vals);

                // Apply group scale if provided
                if (scales != nullptr && group_size > 0) {
                    uint group_idx = (k_tile + k) / group_size;
                    uint num_groups = (K + group_size - 1) / group_size;
                    half scale = scales[row * num_groups + group_idx];
                    for (uint i = 0; i < 8; i++) {
                        w_vals[i] *= scale;
                    }
                }

                // Dot product
                float dot = 0.0f;
                for (uint i = 0; i < 8; i++) {
                    dot += float(x_vals[i]) * float(w_vals[i]);
                }
                acc[r] += dot;
            }
        }
        sync_threadgroup();
    }

    // Reduce across threads using SIMD operations
    for (uint r = 0; r < GEMV_ROWS_PER_BLOCK; r++) {
        acc[r] = simd_sum(acc[r]);
    }

    // Further reduction across SIMD groups using shared memory
    threadgroup float partial_sums[8][GEMV_ROWS_PER_BLOCK];

    if (simd_lane == 0) {
        for (uint r = 0; r < GEMV_ROWS_PER_BLOCK; r++) {
            partial_sums[simd_group][r] = acc[r];
        }
    }
    sync_threadgroup();

    // Final reduction by first SIMD group
    if (simd_group == 0 && simd_lane < 8) {
        for (uint r = 0; r < GEMV_ROWS_PER_BLOCK; r++) {
            float sum = partial_sums[simd_lane][r];
            sum = simd_sum(sum);

            if (simd_lane == 0) {
                uint row = row_base + r;
                if (row < N) {
                    y[row] = half(sum);
                }
            }
        }
    }
}

// =============================================================================
// Optimized GEMV for small K (hidden dim <= 4096)
// Uses full SIMD parallelism without shared memory
// =============================================================================

kernel void exl4_gemv_4bit_small(
    device const half* x [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device half* y [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& group_size [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // One thread per output element, with SIMD cooperation for K reduction
    uint row = gid;
    if (row >= N) return;

    uint K_packed = K / 8;
    float acc = 0.0f;

    // Each thread in SIMD group handles different K elements
    for (uint k = simd_lane * 8; k < K; k += SIMD_SIZE * 8) {
        // Load input values
        half x_vals[8];
        for (uint i = 0; i < 8 && k + i < K; i++) {
            x_vals[i] = x[k + i];
        }

        // Load and dequantize weights
        uint packed = W[row * K_packed + k / 8];
        half w_vals[8];
        dequant_8x4bit(packed, w_vals);

        // Apply scale
        if (scales != nullptr && group_size > 0) {
            uint group_idx = k / group_size;
            uint num_groups = (K + group_size - 1) / group_size;
            half scale = scales[row * num_groups + group_idx];
            for (uint i = 0; i < 8; i++) {
                w_vals[i] *= scale;
            }
        }

        // Accumulate
        for (uint i = 0; i < 8 && k + i < K; i++) {
            acc += float(x_vals[i]) * float(w_vals[i]);
        }
    }

    // SIMD reduction
    acc = simd_sum(acc);

    // First lane writes result
    if (simd_lane == 0) {
        y[row] = half(acc);
    }
}

// =============================================================================
// Batched GEMM: Y = X @ W^T for batch > 1
// Uses simdgroup_matrix for hardware matrix multiply
// =============================================================================

kernel void exl4_gemm_4bit(
    device const half* X [[buffer(0)]],           // Input (M, K)
    device const uint* W [[buffer(1)]],           // Quantized weights (N, K/8)
    device half* Y [[buffer(2)]],                 // Output (M, N)
    device const half* scales [[buffer(3)]],      // Per-group scales
    constant uint& M [[buffer(4)]],               // Batch size
    constant uint& K [[buffer(5)]],               // Input dimension
    constant uint& N [[buffer(6)]],               // Output dimension
    constant uint& group_size [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Tile indices
    uint tile_m = gid.y * TILE_M;
    uint tile_n = gid.x * TILE_N;

    // Threadgroup shared memory
    threadgroup half X_tile[TILE_M * TILE_K];
    threadgroup half W_tile[TILE_K * TILE_N];

    // SIMD group matrices
    simdgroup_matrix<half, TILE_M, TILE_K> matX;
    simdgroup_matrix<half, TILE_K, TILE_N> matW;
    simdgroup_matrix<half, TILE_M, TILE_N> matY;

    // Initialize accumulator
    matY = simdgroup_matrix<half, TILE_M, TILE_N>(0.0h);

    uint K_packed = K / 8;

    // Loop over K in tiles
    for (uint tile_k = 0; tile_k < K; tile_k += TILE_K) {
        // Load X tile
        for (uint i = tid; i < TILE_M * TILE_K; i += GEMV_BLOCK_SIZE) {
            uint m = i / TILE_K;
            uint k = i % TILE_K;
            uint global_m = tile_m + m;
            uint global_k = tile_k + k;

            if (global_m < M && global_k < K) {
                X_tile[i] = X[global_m * K + global_k];
            } else {
                X_tile[i] = 0.0h;
            }
        }

        // Load and dequantize W tile
        for (uint i = tid; i < TILE_K * TILE_N; i += GEMV_BLOCK_SIZE) {
            uint k = i / TILE_N;
            uint n = i % TILE_N;
            uint global_k = tile_k + k;
            uint global_n = tile_n + n;

            if (global_n < N && global_k < K) {
                // Calculate packed position
                uint packed_idx = global_n * K_packed + global_k / 8;
                uint bit_offset = (global_k % 8) * 4;

                uint packed = W[packed_idx];
                uint code = (packed >> bit_offset) & 0xF;
                half val = dequant_4bit(code);

                // Apply scale
                if (scales != nullptr && group_size > 0) {
                    uint group_idx = global_k / group_size;
                    uint num_groups = (K + group_size - 1) / group_size;
                    val *= scales[global_n * num_groups + group_idx];
                }

                W_tile[i] = val;
            } else {
                W_tile[i] = 0.0h;
            }
        }

        sync_threadgroup();

        // Load into SIMD matrices and multiply
        simdgroup_load(matX, X_tile, TILE_K);
        simdgroup_load(matW, W_tile, TILE_N);
        simdgroup_multiply_accumulate(matY, matX, matW, matY);

        sync_threadgroup();
    }

    // Store result
    threadgroup half Y_tile[TILE_M * TILE_N];
    simdgroup_store(matY, Y_tile, TILE_N);

    sync_threadgroup();

    // Write to global memory
    for (uint i = tid; i < TILE_M * TILE_N; i += GEMV_BLOCK_SIZE) {
        uint m = i / TILE_N;
        uint n = i % TILE_N;
        uint global_m = tile_m + m;
        uint global_n = tile_n + n;

        if (global_m < M && global_n < N) {
            Y[global_m * N + global_n] = Y_tile[i];
        }
    }
}

// =============================================================================
// Fused GEMV + Bias + Activation
// =============================================================================

kernel void exl4_gemv_bias_silu(
    device const half* x [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device half* y [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device const half* scales [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    uint row = gid;
    if (row >= N) return;

    uint K_packed = K / 8;
    float acc = 0.0f;

    for (uint k = simd_lane * 8; k < K; k += SIMD_SIZE * 8) {
        half x_vals[8];
        for (uint i = 0; i < 8 && k + i < K; i++) {
            x_vals[i] = x[k + i];
        }

        uint packed = W[row * K_packed + k / 8];
        half w_vals[8];
        dequant_8x4bit(packed, w_vals);

        if (scales != nullptr && group_size > 0) {
            uint group_idx = k / group_size;
            uint num_groups = (K + group_size - 1) / group_size;
            half scale = scales[row * num_groups + group_idx];
            for (uint i = 0; i < 8; i++) {
                w_vals[i] *= scale;
            }
        }

        for (uint i = 0; i < 8 && k + i < K; i++) {
            acc += float(x_vals[i]) * float(w_vals[i]);
        }
    }

    acc = simd_sum(acc);

    if (simd_lane == 0) {
        // Add bias
        if (bias != nullptr) {
            acc += float(bias[row]);
        }
        // Apply SiLU activation
        y[row] = half(silu(acc));
    }
}
