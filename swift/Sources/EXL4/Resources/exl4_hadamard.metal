// exllamav4 - Fast Walsh-Hadamard Transform for Apple Silicon
// Port of hadamard.cu for incoherence processing (QTIP/EXL3)
//
// The Hadamard transform decorrelates weight matrices before quantization,
// spreading information across all coefficients for better compression.
// This is a key component of QTIP-based quantization methods.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "exl4_common.h"

using namespace metal;

// =============================================================================
// In-place butterfly operations
// =============================================================================

inline void hadamard_butterfly(thread half& a, thread half& b) {
    half sum = a + b;
    half diff = a - b;
    a = sum;
    b = diff;
}

inline void hadamard_butterfly_f(thread float& a, thread float& b) {
    float sum = a + b;
    float diff = a - b;
    a = sum;
    b = diff;
}

// =============================================================================
// Register-based Hadamard transforms for small sizes
// =============================================================================

// Size 2 transform
inline void hadamard_2(thread half* x) {
    hadamard_butterfly(x[0], x[1]);
    half scale = half(0.7071067811865476f);  // 1/sqrt(2)
    x[0] *= scale;
    x[1] *= scale;
}

// Size 4 transform
inline void hadamard_4(thread half* x) {
    // Stage 1
    hadamard_butterfly(x[0], x[1]);
    hadamard_butterfly(x[2], x[3]);
    // Stage 2
    hadamard_butterfly(x[0], x[2]);
    hadamard_butterfly(x[1], x[3]);
    // Normalize
    half scale = half(0.5f);  // 1/sqrt(4)
    for (int i = 0; i < 4; i++) x[i] *= scale;
}

// Size 8 transform (fits in registers)
inline void hadamard_8(thread half* x) {
    // Stage 1: pairs (0,1), (2,3), (4,5), (6,7)
    hadamard_butterfly(x[0], x[1]);
    hadamard_butterfly(x[2], x[3]);
    hadamard_butterfly(x[4], x[5]);
    hadamard_butterfly(x[6], x[7]);

    // Stage 2: pairs (0,2), (1,3), (4,6), (5,7)
    hadamard_butterfly(x[0], x[2]);
    hadamard_butterfly(x[1], x[3]);
    hadamard_butterfly(x[4], x[6]);
    hadamard_butterfly(x[5], x[7]);

    // Stage 3: pairs (0,4), (1,5), (2,6), (3,7)
    hadamard_butterfly(x[0], x[4]);
    hadamard_butterfly(x[1], x[5]);
    hadamard_butterfly(x[2], x[6]);
    hadamard_butterfly(x[3], x[7]);

    // Normalize: 1/sqrt(8) = 0.3535533906
    half scale = half(0.3535533906f);
    for (int i = 0; i < 8; i++) x[i] *= scale;
}

// Size 16 transform
inline void hadamard_16(thread half* x) {
    // Stage 1: distance 1
    for (int i = 0; i < 16; i += 2) {
        hadamard_butterfly(x[i], x[i + 1]);
    }
    // Stage 2: distance 2
    for (int i = 0; i < 16; i += 4) {
        hadamard_butterfly(x[i], x[i + 2]);
        hadamard_butterfly(x[i + 1], x[i + 3]);
    }
    // Stage 3: distance 4
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; j++) {
            hadamard_butterfly(x[i + j], x[i + j + 4]);
        }
    }
    // Stage 4: distance 8
    for (int i = 0; i < 8; i++) {
        hadamard_butterfly(x[i], x[i + 8]);
    }
    // Normalize: 1/sqrt(16) = 0.25
    for (int i = 0; i < 16; i++) x[i] *= half(0.25f);
}

// =============================================================================
// SIMD-accelerated Hadamard transform for size 32
// Uses shuffle operations for efficient inter-thread communication
// =============================================================================

inline half hadamard_32_simd(half val, uint lane) {
    // Stage 1: distance 1
    half other = simd_shuffle_xor(val, 1);
    val = (lane & 1) ? (other - val) : (val + other);

    // Stage 2: distance 2
    other = simd_shuffle_xor(val, 2);
    val = (lane & 2) ? (other - val) : (val + other);

    // Stage 3: distance 4
    other = simd_shuffle_xor(val, 4);
    val = (lane & 4) ? (other - val) : (val + other);

    // Stage 4: distance 8
    other = simd_shuffle_xor(val, 8);
    val = (lane & 8) ? (other - val) : (val + other);

    // Stage 5: distance 16
    other = simd_shuffle_xor(val, 16);
    val = (lane & 16) ? (other - val) : (val + other);

    // Normalize: 1/sqrt(32) = 0.1767766953
    return val * half(0.1767766953f);
}

// Float version for higher precision
inline float hadamard_32_simd_f(float val, uint lane) {
    float other = simd_shuffle_xor(val, 1);
    val = (lane & 1) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 2);
    val = (lane & 2) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 4);
    val = (lane & 4) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 8);
    val = (lane & 8) ? (other - val) : (val + other);

    other = simd_shuffle_xor(val, 16);
    val = (lane & 16) ? (other - val) : (val + other);

    return val * 0.1767766953f;
}

// =============================================================================
// Kernel: Hadamard transform for size 128 (EXL3 standard: had_k = 128)
// 4 SIMD groups of 32 combined with threadgroup memory
// =============================================================================

kernel void hadamard_128(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* random_signs [[buffer(2)]],  // Optional random sign flips
    constant uint& num_rows [[buffer(3)]],
    constant uint& row_stride [[buffer(4)]],
    constant bool& apply_signs [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    if (row >= num_rows) return;

    // Each SIMD group handles 32 elements (4 groups for 128 total)
    uint base_idx = row * row_stride + simd_group * 32;

    // Load value
    half val = input[base_idx + simd_lane];

    // Apply optional random sign flip (for signed Hadamard)
    if (apply_signs && random_signs != nullptr) {
        // Signs encoded as bits in half values
        uint sign_idx = (base_idx + simd_lane) / 16;
        ushort sign_bits = as_type<ushort>(random_signs[sign_idx]);
        if (sign_bits & (1u << (simd_lane % 16))) {
            val = -val;
        }
    }

    // Size-32 Hadamard within SIMD group
    val = hadamard_32_simd(val, simd_lane);

    // Store to threadgroup memory for cross-group stages
    threadgroup half shared[128];
    shared[simd_group * 32 + simd_lane] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Two more stages to complete 128-element transform (128 = 32 * 4)

    // Stage 6: distance 32 (combine pairs of SIMD groups)
    if (simd_group < 2) {
        uint idx = simd_group * 64 + simd_lane;
        half a = shared[idx];
        half b = shared[idx + 32];
        hadamard_butterfly(a, b);
        shared[idx] = a;
        shared[idx + 32] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 7: distance 64 (final stage)
    if (simd_group == 0) {
        half a = shared[simd_lane];
        half b = shared[simd_lane + 64];
        hadamard_butterfly(a, b);
        // Normalize for stages 6 & 7: 1/sqrt(4) = 0.5
        shared[simd_lane] = a * 0.5h;
        shared[simd_lane + 64] = b * 0.5h;
    }
    if (simd_group == 1) {
        half a = shared[32 + simd_lane];
        half b = shared[32 + simd_lane + 64];
        hadamard_butterfly(a, b);
        shared[32 + simd_lane] = a * 0.5h;
        shared[32 + simd_lane + 64] = b * 0.5h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write output
    output[base_idx + simd_lane] = shared[simd_group * 32 + simd_lane];
}

// =============================================================================
// Inverse Hadamard (same as forward for orthogonal Hadamard: H @ H = n * I)
// =============================================================================

kernel void hadamard_128_inverse(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* random_signs [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& row_stride [[buffer(4)]],
    constant bool& apply_signs [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    if (row >= num_rows) return;

    uint base_idx = row * row_stride + simd_group * 32;

    half val = input[base_idx + simd_lane];

    // Forward transform (same as inverse)
    val = hadamard_32_simd(val, simd_lane);

    threadgroup half shared[128];
    shared[simd_group * 32 + simd_lane] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group < 2) {
        uint idx = simd_group * 64 + simd_lane;
        half a = shared[idx];
        half b = shared[idx + 32];
        hadamard_butterfly(a, b);
        shared[idx] = a;
        shared[idx + 32] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        half a = shared[simd_lane];
        half b = shared[simd_lane + 64];
        hadamard_butterfly(a, b);
        shared[simd_lane] = a * 0.5h;
        shared[simd_lane + 64] = b * 0.5h;
    }
    if (simd_group == 1) {
        half a = shared[32 + simd_lane];
        half b = shared[32 + simd_lane + 64];
        hadamard_butterfly(a, b);
        shared[32 + simd_lane] = a * 0.5h;
        shared[32 + simd_lane + 64] = b * 0.5h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply inverse sign flip
    half result = shared[simd_group * 32 + simd_lane];
    if (apply_signs && random_signs != nullptr) {
        uint sign_idx = (base_idx + simd_lane) / 16;
        ushort sign_bits = as_type<ushort>(random_signs[sign_idx]);
        if (sign_bits & (1u << (simd_lane % 16))) {
            result = -result;
        }
    }

    output[base_idx + simd_lane] = result;
}

// =============================================================================
// Hadamard 64 (for smaller models or head dimensions)
// =============================================================================

kernel void hadamard_64(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    constant uint& row_stride [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    if (row >= num_rows) return;

    // 2 SIMD groups of 32 for 64 elements
    uint base_idx = row * row_stride + simd_group * 32;

    half val = input[base_idx + simd_lane];
    val = hadamard_32_simd(val, simd_lane);

    threadgroup half shared[64];
    shared[simd_group * 32 + simd_lane] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final stage: distance 32
    if (simd_group == 0) {
        half a = shared[simd_lane];
        half b = shared[simd_lane + 32];
        hadamard_butterfly(a, b);
        // 1/sqrt(2) for this stage
        shared[simd_lane] = a * half(0.7071067811865476f);
        shared[simd_lane + 32] = b * half(0.7071067811865476f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    output[base_idx + simd_lane] = shared[simd_group * 32 + simd_lane];
}

// =============================================================================
// Hadamard 256 (for larger hidden dimensions)
// =============================================================================

kernel void hadamard_256(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    constant uint& row_stride [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    if (row >= num_rows) return;

    // 8 SIMD groups of 32 for 256 elements
    uint base_idx = row * row_stride + simd_group * 32;

    half val = input[base_idx + simd_lane];
    val = hadamard_32_simd(val, simd_lane);

    threadgroup half shared[256];
    shared[simd_group * 32 + simd_lane] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 6: distance 32 (4 pairs)
    if (simd_group < 4) {
        uint idx = simd_group * 64 + simd_lane;
        half a = shared[idx];
        half b = shared[idx + 32];
        hadamard_butterfly(a, b);
        shared[idx] = a;
        shared[idx + 32] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 7: distance 64 (2 pairs)
    if (simd_group < 2) {
        uint idx = simd_group * 128 + simd_lane;
        half a = shared[idx];
        half b = shared[idx + 64];
        hadamard_butterfly(a, b);
        shared[idx] = a;
        shared[idx + 64] = b;

        a = shared[idx + 32];
        b = shared[idx + 96];
        hadamard_butterfly(a, b);
        shared[idx + 32] = a;
        shared[idx + 96] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 8: distance 128 (final)
    if (simd_group == 0) {
        for (uint i = simd_lane; i < 128; i += 32) {
            half a = shared[i];
            half b = shared[i + 128];
            hadamard_butterfly(a, b);
            // Normalize for stages 6,7,8: 1/sqrt(8) = 0.3535533906
            shared[i] = a * half(0.3535533906f);
            shared[i + 128] = b * half(0.3535533906f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    output[base_idx + simd_lane] = shared[simd_group * 32 + simd_lane];
}

// =============================================================================
// Fused Hadamard + Scale (for quantization preprocessing)
// =============================================================================

kernel void hadamard_128_scale(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    device const half* scale [[buffer(2)]],  // Per-element scale
    constant uint& num_rows [[buffer(3)]],
    constant uint& row_stride [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    uint row = gid.x;
    if (row >= num_rows) return;

    uint base_idx = row * row_stride + simd_group * 32;

    // Load and apply input scale
    half val = input[base_idx + simd_lane];
    if (scale != nullptr) {
        val *= scale[simd_group * 32 + simd_lane];
    }

    val = hadamard_32_simd(val, simd_lane);

    threadgroup half shared[128];
    shared[simd_group * 32 + simd_lane] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group < 2) {
        uint idx = simd_group * 64 + simd_lane;
        half a = shared[idx];
        half b = shared[idx + 32];
        hadamard_butterfly(a, b);
        shared[idx] = a;
        shared[idx + 32] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        half a = shared[simd_lane];
        half b = shared[simd_lane + 64];
        hadamard_butterfly(a, b);
        shared[simd_lane] = a * 0.5h;
        shared[simd_lane + 64] = b * 0.5h;
    }
    if (simd_group == 1) {
        half a = shared[32 + simd_lane];
        half b = shared[32 + simd_lane + 64];
        hadamard_butterfly(a, b);
        shared[32 + simd_lane] = a * 0.5h;
        shared[32 + simd_lane + 64] = b * 0.5h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    output[base_idx + simd_lane] = shared[simd_group * 32 + simd_lane];
}
