// exllamav4 - Apple Silicon port of exllamav3
// Common definitions and utilities for Metal kernels

#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>

using namespace metal;

// =============================================================================
// EXL4 Quantization Constants (derived from EXL3/QTIP)
// =============================================================================

// Codebook scale factor for dequantization
constant float CODEBOOK_SCALE = 1.24371088f;

// MCG (Multiplicative Congruential Generator) constants for procedural codebook
constant uint CODEBOOK_MCG_MULT = 0xCBAC1FED;
constant uint CODEBOOK_MUL1_MULT = 0x83DCD12D;

// =============================================================================
// Tile sizes for simdgroup_matrix operations
// Apple Silicon AMX supports 8x8 tiles natively
// =============================================================================

constant uint TILE_M = 8;
constant uint TILE_N = 8;
constant uint TILE_K = 8;

// SIMD group size on Apple GPUs (always 32)
constant uint SIMD_SIZE = 32;

// Maximum threads per threadgroup
constant uint MAX_THREADS_PER_TG = 1024;

// =============================================================================
// Type aliases for clarity
// =============================================================================

typedef half float16_t;
typedef half2 float16x2_t;
typedef half4 float16x4_t;
typedef float float32_t;
typedef float2 float32x2_t;
typedef float4 float32x4_t;

// =============================================================================
// Bit manipulation helpers
// =============================================================================

// Extract bits from packed quantized data
inline uint extract_bits(uint packed, uint bit_offset, uint num_bits) {
    uint mask = (1u << num_bits) - 1u;
    return (packed >> bit_offset) & mask;
}

// Pack bits into a word
inline uint pack_bits(uint value, uint bit_offset, uint num_bits) {
    uint mask = (1u << num_bits) - 1u;
    return (value & mask) << bit_offset;
}

// =============================================================================
// Dequantization functions
// =============================================================================

// Dequantize 4-bit code to float16
// Maps codes 0-15 to centered range scaled by CODEBOOK_SCALE
inline half dequant_4bit(uint code) {
    // 4-bit codes: 0-15, centered around 7.5
    float centered = (float(code) - 7.5f) / 7.5f;
    return half(centered * CODEBOOK_SCALE);
}

// Dequantize 3-bit code to float16
inline half dequant_3bit(uint code) {
    // 3-bit codes: 0-7, centered around 3.5
    float centered = (float(code) - 3.5f) / 3.5f;
    return half(centered * CODEBOOK_SCALE);
}

// Dequantize 2-bit code to float16
inline half dequant_2bit(uint code) {
    // 2-bit codes: 0-3, centered around 1.5
    float centered = (float(code) - 1.5f) / 1.5f;
    return half(centered * CODEBOOK_SCALE);
}

// General N-bit dequantization
inline half dequant_nbits(uint code, uint bits) {
    float max_val = float((1u << bits) - 1u);
    float centered = (float(code) - max_val * 0.5f) / (max_val * 0.5f);
    return half(centered * CODEBOOK_SCALE);
}

// EXL3-style procedural codebook dequantization
// Uses multiplicative congruential generator for higher quality
inline float dequant_exl3_procedural(uint code, uint K, bool use_mcg, bool use_mul1) {
    uint mult = use_mcg ? CODEBOOK_MCG_MULT : (use_mul1 ? CODEBOOK_MUL1_MULT : 1u);
    uint scaled_code = code * mult;

    // Convert to normalized float in range [-1, 1]
    float normalized = (float(scaled_code) / float(1u << 16)) * 2.0f - 1.0f;
    return normalized * CODEBOOK_SCALE;
}

// =============================================================================
// Vector load/store helpers
// =============================================================================

// Load half4 from device memory with bounds checking
inline half4 load_half4_safe(device const half* ptr, uint idx, uint max_idx) {
    half4 result;
    result.x = (idx + 0 < max_idx) ? ptr[idx + 0] : half(0);
    result.y = (idx + 1 < max_idx) ? ptr[idx + 1] : half(0);
    result.z = (idx + 2 < max_idx) ? ptr[idx + 2] : half(0);
    result.w = (idx + 3 < max_idx) ? ptr[idx + 3] : half(0);
    return result;
}

// Store half4 to device memory with bounds checking
inline void store_half4_safe(device half* ptr, uint idx, uint max_idx, half4 val) {
    if (idx + 0 < max_idx) ptr[idx + 0] = val.x;
    if (idx + 1 < max_idx) ptr[idx + 1] = val.y;
    if (idx + 2 < max_idx) ptr[idx + 2] = val.z;
    if (idx + 3 < max_idx) ptr[idx + 3] = val.w;
}

// =============================================================================
// SIMD group utilities
// =============================================================================

// Broadcast value from lane 0 to all lanes
template<typename T>
inline T simd_broadcast_first(T val) {
    return simd_shuffle(val, 0);
}

// Reduce sum across SIMD group
inline float simd_reduce_sum(float val) {
    return simd_sum(val);
}

inline half simd_reduce_sum_h(half val) {
    return half(simd_sum(float(val)));
}

// Reduce max across SIMD group
inline float simd_reduce_max(float val) {
    return simd_max(val);
}

// =============================================================================
// Threadgroup memory barrier
// =============================================================================

inline void sync_threadgroup() {
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void sync_simdgroup() {
    simdgroup_barrier(mem_flags::mem_none);
}

// =============================================================================
// Fast math helpers
// =============================================================================

// Fast reciprocal square root
inline float fast_rsqrt(float x) {
    return rsqrt(x);
}

// Fast exponential (for softmax)
inline float fast_exp(float x) {
    return exp(x);
}

// Fast tanh (for activation functions)
inline float fast_tanh(float x) {
    return tanh(x);
}

// GELU activation approximation
inline float gelu_approx(float x) {
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanh(sqrt_2_over_pi * (x + coeff * x3)));
}

// SiLU (Swish) activation
inline float silu(float x) {
    return x / (1.0f + exp(-x));
}

inline half silu_h(half x) {
    return half(silu(float(x)));
}
