// exllamav4 - Multi-Head Attention kernels for Apple Silicon
// Implements scaled dot-product attention with KV cache support
//
// Supports:
// - Standard Multi-Head Attention (MHA)
// - Grouped Query Attention (GQA)
// - Multi-Query Attention (MQA)
// - Flash Attention-style tiled computation

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
#include "exl4_common.h"

using namespace metal;

// =============================================================================
// Configuration
// =============================================================================

constant uint ATTN_BLOCK_SIZE = 256;
constant uint ATTN_TILE_Q = 64;      // Queries per tile
constant uint ATTN_TILE_KV = 64;     // KV pairs per tile
constant float NEG_INF = -1e9f;      // For causal masking

// =============================================================================
// Single-query attention (decode phase)
// Optimized for batch=1, seq_len=1 which is the common inference case
// =============================================================================

kernel void attention_decode(
    device const half* Q [[buffer(0)]],       // Query (1, num_heads, head_dim)
    device const half* K_cache [[buffer(1)]], // Key cache (max_seq, num_kv_heads, head_dim)
    device const half* V_cache [[buffer(2)]], // Value cache (max_seq, num_kv_heads, head_dim)
    device half* output [[buffer(3)]],        // Output (1, num_heads, head_dim)
    constant uint& seq_len [[buffer(4)]],     // Current sequence length
    constant uint& num_heads [[buffer(5)]],
    constant uint& num_kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],      // 1/sqrt(head_dim)
    uint head_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    if (head_idx >= num_heads) return;

    // GQA: map Q head to KV head
    uint kv_head_idx = head_idx / (num_heads / num_kv_heads);

    // Load query into shared memory
    threadgroup half q_shared[256];  // Assuming head_dim <= 256
    for (uint i = tid; i < head_dim; i += ATTN_BLOCK_SIZE) {
        q_shared[i] = Q[head_idx * head_dim + i];
    }
    sync_threadgroup();

    // Compute attention scores and accumulate weighted values
    threadgroup float scores[1024];  // Max seq length per block
    threadgroup float max_score[1];
    threadgroup float sum_exp[1];

    // Phase 1: Compute Q @ K^T scores
    float thread_max = NEG_INF;

    for (uint k_idx = tid; k_idx < seq_len; k_idx += ATTN_BLOCK_SIZE) {
        float score = 0.0f;

        // Dot product Q @ K[k_idx]
        uint k_offset = k_idx * num_kv_heads * head_dim + kv_head_idx * head_dim;
        for (uint d = 0; d < head_dim; d++) {
            score += float(q_shared[d]) * float(K_cache[k_offset + d]);
        }
        score *= scale;

        scores[k_idx] = score;
        thread_max = max(thread_max, score);
    }

    // Reduce max across threads
    thread_max = simd_max(thread_max);

    threadgroup float partial_max[8];
    if (simd_lane == 0) {
        partial_max[simd_group] = thread_max;
    }
    sync_threadgroup();

    if (simd_group == 0 && simd_lane < 8) {
        thread_max = partial_max[simd_lane];
        thread_max = simd_max(thread_max);
        if (simd_lane == 0) {
            max_score[0] = thread_max;
        }
    }
    sync_threadgroup();

    float global_max = max_score[0];

    // Phase 2: Compute softmax numerator (exp(score - max))
    float thread_sum = 0.0f;

    for (uint k_idx = tid; k_idx < seq_len; k_idx += ATTN_BLOCK_SIZE) {
        float exp_score = exp(scores[k_idx] - global_max);
        scores[k_idx] = exp_score;
        thread_sum += exp_score;
    }

    // Reduce sum
    thread_sum = simd_sum(thread_sum);

    threadgroup float partial_sum[8];
    if (simd_lane == 0) {
        partial_sum[simd_group] = thread_sum;
    }
    sync_threadgroup();

    if (simd_group == 0 && simd_lane < 8) {
        thread_sum = partial_sum[simd_lane];
        thread_sum = simd_sum(thread_sum);
        if (simd_lane == 0) {
            sum_exp[0] = thread_sum;
        }
    }
    sync_threadgroup();

    float inv_sum = 1.0f / sum_exp[0];

    // Phase 3: Compute weighted sum of values
    // Each thread handles a portion of head_dim
    for (uint d = tid; d < head_dim; d += ATTN_BLOCK_SIZE) {
        float acc = 0.0f;

        for (uint v_idx = 0; v_idx < seq_len; v_idx++) {
            float weight = scores[v_idx] * inv_sum;
            uint v_offset = v_idx * num_kv_heads * head_dim + kv_head_idx * head_dim;
            acc += weight * float(V_cache[v_offset + d]);
        }

        output[head_idx * head_dim + d] = half(acc);
    }
}

// =============================================================================
// Flash Attention-style tiled attention (prefill phase)
// Memory efficient for long sequences
// =============================================================================

kernel void attention_flash(
    device const half* Q [[buffer(0)]],       // (seq_q, num_heads, head_dim)
    device const half* K [[buffer(1)]],       // (seq_kv, num_kv_heads, head_dim)
    device const half* V [[buffer(2)]],       // (seq_kv, num_kv_heads, head_dim)
    device half* output [[buffer(3)]],        // (seq_q, num_heads, head_dim)
    constant uint& seq_q [[buffer(4)]],
    constant uint& seq_kv [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant bool& causal [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint q_tile_idx = gid.x;
    uint head_idx = gid.y;

    if (head_idx >= num_heads) return;

    uint kv_head_idx = head_idx / (num_heads / num_kv_heads);
    uint q_start = q_tile_idx * ATTN_TILE_Q;

    if (q_start >= seq_q) return;

    // Shared memory
    threadgroup half Q_tile[ATTN_TILE_Q * 128];  // Q tile
    threadgroup half K_tile[ATTN_TILE_KV * 128]; // K tile
    threadgroup half V_tile[ATTN_TILE_KV * 128]; // V tile
    threadgroup float S_tile[ATTN_TILE_Q * ATTN_TILE_KV];  // Attention scores
    threadgroup float O_tile[ATTN_TILE_Q * 128]; // Output accumulator
    threadgroup float m_tile[ATTN_TILE_Q];       // Max scores per query
    threadgroup float l_tile[ATTN_TILE_Q];       // Sum of exp scores per query

    // Initialize
    for (uint i = tid; i < ATTN_TILE_Q; i += ATTN_BLOCK_SIZE) {
        m_tile[i] = NEG_INF;
        l_tile[i] = 0.0f;
    }
    for (uint i = tid; i < ATTN_TILE_Q * head_dim; i += ATTN_BLOCK_SIZE) {
        O_tile[i] = 0.0f;
    }
    sync_threadgroup();

    // Load Q tile
    uint q_end = min(q_start + ATTN_TILE_Q, seq_q);
    for (uint i = tid; i < (q_end - q_start) * head_dim; i += ATTN_BLOCK_SIZE) {
        uint q_idx = i / head_dim;
        uint d = i % head_dim;
        uint global_q = q_start + q_idx;
        Q_tile[q_idx * head_dim + d] = Q[global_q * num_heads * head_dim + head_idx * head_dim + d];
    }
    sync_threadgroup();

    // Process KV tiles
    for (uint kv_start = 0; kv_start < seq_kv; kv_start += ATTN_TILE_KV) {
        uint kv_end = min(kv_start + ATTN_TILE_KV, seq_kv);

        // Load K and V tiles
        for (uint i = tid; i < (kv_end - kv_start) * head_dim; i += ATTN_BLOCK_SIZE) {
            uint kv_idx = i / head_dim;
            uint d = i % head_dim;
            uint global_kv = kv_start + kv_idx;
            K_tile[kv_idx * head_dim + d] = K[global_kv * num_kv_heads * head_dim + kv_head_idx * head_dim + d];
            V_tile[kv_idx * head_dim + d] = V[global_kv * num_kv_heads * head_dim + kv_head_idx * head_dim + d];
        }
        sync_threadgroup();

        // Compute S = Q @ K^T
        for (uint i = tid; i < ATTN_TILE_Q * ATTN_TILE_KV; i += ATTN_BLOCK_SIZE) {
            uint q_idx = i / ATTN_TILE_KV;
            uint kv_idx = i % ATTN_TILE_KV;

            uint global_q = q_start + q_idx;
            uint global_kv = kv_start + kv_idx;

            // Causal mask
            if (causal && global_kv > global_q) {
                S_tile[i] = NEG_INF;
                continue;
            }

            if (q_idx >= (q_end - q_start) || kv_idx >= (kv_end - kv_start)) {
                S_tile[i] = NEG_INF;
                continue;
            }

            float score = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                score += float(Q_tile[q_idx * head_dim + d]) * float(K_tile[kv_idx * head_dim + d]);
            }
            S_tile[i] = score * scale;
        }
        sync_threadgroup();

        // Online softmax update
        for (uint q_idx = tid / ATTN_TILE_KV; q_idx < min(ATTN_TILE_Q, q_end - q_start); q_idx += ATTN_BLOCK_SIZE / ATTN_TILE_KV) {
            // Find max for this query
            float row_max = NEG_INF;
            for (uint kv_idx = 0; kv_idx < min(ATTN_TILE_KV, kv_end - kv_start); kv_idx++) {
                row_max = max(row_max, S_tile[q_idx * ATTN_TILE_KV + kv_idx]);
            }

            // Update running max and rescale
            float prev_max = m_tile[q_idx];
            float new_max = max(prev_max, row_max);

            float rescale = exp(prev_max - new_max);
            float new_sum = l_tile[q_idx] * rescale;

            // Rescale output accumulator
            for (uint d = 0; d < head_dim; d++) {
                O_tile[q_idx * head_dim + d] *= rescale;
            }

            // Add new contributions
            for (uint kv_idx = 0; kv_idx < min(ATTN_TILE_KV, kv_end - kv_start); kv_idx++) {
                float exp_score = exp(S_tile[q_idx * ATTN_TILE_KV + kv_idx] - new_max);
                new_sum += exp_score;

                for (uint d = 0; d < head_dim; d++) {
                    O_tile[q_idx * head_dim + d] += exp_score * float(V_tile[kv_idx * head_dim + d]);
                }
            }

            m_tile[q_idx] = new_max;
            l_tile[q_idx] = new_sum;
        }
        sync_threadgroup();
    }

    // Normalize and write output
    for (uint i = tid; i < (q_end - q_start) * head_dim; i += ATTN_BLOCK_SIZE) {
        uint q_idx = i / head_dim;
        uint d = i % head_dim;
        uint global_q = q_start + q_idx;

        float normalized = O_tile[q_idx * head_dim + d] / l_tile[q_idx];
        output[global_q * num_heads * head_dim + head_idx * head_dim + d] = half(normalized);
    }
}

// =============================================================================
// Paged attention (for efficient KV cache memory management)
// =============================================================================

kernel void attention_paged(
    device const half* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device half* output [[buffer(3)]],
    device const int* block_tables [[buffer(4)]],  // (batch, max_blocks)
    device const int* context_lens [[buffer(5)]],  // (batch,)
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant uint& block_size [[buffer(9)]],       // Tokens per block
    constant uint& max_context_len [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint batch_idx = gid.z;
    uint head_idx = gid.y;

    if (head_idx >= num_heads) return;

    uint kv_head_idx = head_idx / (num_heads / num_kv_heads);
    int context_len = context_lens[batch_idx];

    if (context_len <= 0) return;

    // Load query
    threadgroup half q_shared[256];
    for (uint i = tid; i < head_dim; i += ATTN_BLOCK_SIZE) {
        q_shared[i] = Q[batch_idx * num_heads * head_dim + head_idx * head_dim + i];
    }
    sync_threadgroup();

    // Attention computation with paged KV cache
    threadgroup float scores[1024];
    threadgroup float max_score[1];
    threadgroup float sum_exp[1];

    float thread_max = NEG_INF;

    // Process each block
    int num_blocks = (context_len + block_size - 1) / block_size;

    for (int blk = 0; blk < num_blocks; blk++) {
        int block_idx = block_tables[batch_idx * ((max_context_len + block_size - 1) / block_size) + blk];
        int block_start = blk * block_size;
        int block_end = min(block_start + (int)block_size, context_len);

        for (int k_pos = block_start + tid; k_pos < block_end; k_pos += ATTN_BLOCK_SIZE) {
            int local_pos = k_pos - block_start;

            float score = 0.0f;
            uint k_offset = block_idx * block_size * num_kv_heads * head_dim +
                           local_pos * num_kv_heads * head_dim +
                           kv_head_idx * head_dim;

            for (uint d = 0; d < head_dim; d++) {
                score += float(q_shared[d]) * float(K_cache[k_offset + d]);
            }
            score *= scale;

            scores[k_pos] = score;
            thread_max = max(thread_max, score);
        }
    }

    // Reduce max
    thread_max = simd_max(thread_max);
    threadgroup float partial_max[8];
    if (simd_lane == 0) partial_max[simd_group] = thread_max;
    sync_threadgroup();

    if (simd_group == 0 && simd_lane < 8) {
        thread_max = partial_max[simd_lane];
        thread_max = simd_max(thread_max);
        if (simd_lane == 0) max_score[0] = thread_max;
    }
    sync_threadgroup();

    float global_max = max_score[0];

    // Softmax
    float thread_sum = 0.0f;
    for (int k_pos = tid; k_pos < context_len; k_pos += ATTN_BLOCK_SIZE) {
        float exp_score = exp(scores[k_pos] - global_max);
        scores[k_pos] = exp_score;
        thread_sum += exp_score;
    }

    thread_sum = simd_sum(thread_sum);
    threadgroup float partial_sum[8];
    if (simd_lane == 0) partial_sum[simd_group] = thread_sum;
    sync_threadgroup();

    if (simd_group == 0 && simd_lane < 8) {
        thread_sum = partial_sum[simd_lane];
        thread_sum = simd_sum(thread_sum);
        if (simd_lane == 0) sum_exp[0] = thread_sum;
    }
    sync_threadgroup();

    float inv_sum = 1.0f / sum_exp[0];

    // Weighted sum
    for (uint d = tid; d < head_dim; d += ATTN_BLOCK_SIZE) {
        float acc = 0.0f;

        for (int blk = 0; blk < num_blocks; blk++) {
            int block_idx = block_tables[batch_idx * ((max_context_len + block_size - 1) / block_size) + blk];
            int block_start = blk * block_size;
            int block_end = min(block_start + (int)block_size, context_len);

            for (int v_pos = block_start; v_pos < block_end; v_pos++) {
                int local_pos = v_pos - block_start;
                float weight = scores[v_pos] * inv_sum;

                uint v_offset = block_idx * block_size * num_kv_heads * head_dim +
                               local_pos * num_kv_heads * head_dim +
                               kv_head_idx * head_dim;

                acc += weight * float(V_cache[v_offset + d]);
            }
        }

        output[batch_idx * num_heads * head_dim + head_idx * head_dim + d] = half(acc);
    }
}

// =============================================================================
// Attention with simdgroup_matrix (experimental)
// Uses hardware matrix units for Q @ K^T computation
// =============================================================================

kernel void attention_simd_matrix(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* output [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint head_idx = gid.y;
    if (head_idx >= num_heads) return;

    // Use simdgroup_matrix for small attention (seq_len <= 64)
    // For each 8x8 tile of the attention matrix

    threadgroup half Q_tile[TILE_M * TILE_K];
    threadgroup half K_tile[TILE_K * TILE_N];
    threadgroup half S_tile[TILE_M * TILE_N];

    simdgroup_matrix<half, TILE_M, TILE_K> matQ;
    simdgroup_matrix<half, TILE_K, TILE_N> matK;
    simdgroup_matrix<half, TILE_M, TILE_N> matS;

    // Process 8x8 tiles of attention scores
    uint num_q_tiles = (seq_len + TILE_M - 1) / TILE_M;
    uint num_k_tiles = (seq_len + TILE_N - 1) / TILE_N;

    for (uint q_tile = 0; q_tile < num_q_tiles; q_tile++) {
        for (uint k_tile = 0; k_tile < num_k_tiles; k_tile++) {
            // Initialize accumulator
            matS = simdgroup_matrix<half, TILE_M, TILE_N>(0.0h);

            // Accumulate over head_dim
            for (uint d_tile = 0; d_tile < head_dim; d_tile += TILE_K) {
                // Load Q tile (M x K)
                for (uint i = tid; i < TILE_M * TILE_K; i += ATTN_BLOCK_SIZE) {
                    uint m = i / TILE_K;
                    uint k = i % TILE_K;
                    uint global_m = q_tile * TILE_M + m;
                    uint global_k = d_tile + k;

                    if (global_m < seq_len && global_k < head_dim) {
                        Q_tile[i] = Q[global_m * num_heads * head_dim + head_idx * head_dim + global_k];
                    } else {
                        Q_tile[i] = 0.0h;
                    }
                }

                // Load K tile (K x N) - transposed from K (N x K)
                for (uint i = tid; i < TILE_K * TILE_N; i += ATTN_BLOCK_SIZE) {
                    uint k = i / TILE_N;
                    uint n = i % TILE_N;
                    uint global_n = k_tile * TILE_N + n;
                    uint global_k = d_tile + k;

                    if (global_n < seq_len && global_k < head_dim) {
                        K_tile[i] = K[global_n * num_heads * head_dim + head_idx * head_dim + global_k];
                    } else {
                        K_tile[i] = 0.0h;
                    }
                }

                sync_threadgroup();

                simdgroup_load(matQ, Q_tile, TILE_K);
                simdgroup_load(matK, K_tile, TILE_N);
                simdgroup_multiply_accumulate(matS, matQ, matK, matS);

                sync_threadgroup();
            }

            // Store attention scores (would need softmax here)
            simdgroup_store(matS, S_tile, TILE_N);
            sync_threadgroup();

            // Scale scores
            for (uint i = tid; i < TILE_M * TILE_N; i += ATTN_BLOCK_SIZE) {
                S_tile[i] = half(float(S_tile[i]) * scale);
            }
            sync_threadgroup();
        }
    }

    // Note: Full implementation would include softmax and V multiplication
    // This is a demonstration of using simdgroup_matrix for attention
}
