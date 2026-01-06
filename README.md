# exllamav4

Apple Silicon port of [exllamav3](https://github.com/turboderp/exllamav3) - Efficient 4-bit quantized LLM inference using Metal and MLX.

## Features

- **4-bit Quantization**: EXL4 format based on QTIP/EXL3 with procedural codebook
- **Metal Kernels**: Custom GPU shaders for Apple Silicon (M1/M2/M3/M4)
  - `exl4_gemv.metal` - Quantized GEMV with simdgroup_matrix
  - `exl4_hadamard.metal` - Fast Walsh-Hadamard transform
  - `exl4_norm.metal` - RMSNorm and LayerNorm
  - `exl4_rope.metal` - Rotary Position Embeddings
  - `exl4_attention.metal` - Flash-style attention
- **Python/MLX Integration**: High-level API for model inference
- **iOS Support**: Metal shaders work on iPhone/iPad

## Project Structure

```
exllamav4/
├── metal/                 # Metal shader source files
│   ├── exl4_common.h      # Shared definitions
│   ├── exl4_gemv.metal    # Quantized matrix-vector multiply
│   ├── exl4_hadamard.metal# Walsh-Hadamard transform
│   ├── exl4_norm.metal    # Normalization kernels
│   ├── exl4_rope.metal    # Rotary position embeddings
│   └── exl4_attention.metal# Multi-head attention
├── python/                # Python/MLX integration
│   ├── __init__.py
│   ├── exl4_ops.py        # Core MLX operations
│   ├── exl4_metal.py      # Custom Metal kernel bindings
│   ├── model_loader.py    # HuggingFace model loading
│   └── inference.py       # Text generation API
├── swift/                 # Swift/iOS package
│   ├── Package.swift
│   ├── Sources/EXL4/      # Swift bindings
│   └── Examples/          # iOS usage examples
├── tests/
│   ├── test_ops.py        # Unit tests
│   ├── test_inference.py  # End-to-end tests
│   └── benchmark.py       # Performance benchmarks
└── pyproject.toml
```

## Installation

```bash
# Install MLX
pip install mlx

# Clone and install exllamav4
cd exllamav4
pip install -e .
```

## Usage

```python
from exllamav4 import (
    rms_norm,
    scaled_dot_product_attention,
    precompute_rope_cache,
    apply_rope,
    EXL4Linear,
    pack_4bit,
    dequantize_4bit,
)

# RMS Normalization
import mlx.core as mx
x = mx.random.normal((1, 4096))
weight = mx.ones((4096,))
out = rms_norm(x, weight)

# Attention with RoPE
cos_cache, sin_cache = precompute_rope_cache(2048, head_dim=128)
q = apply_rope(q, cos_cache, sin_cache, positions)
k = apply_rope(k, cos_cache, sin_cache, positions)
out = scaled_dot_product_attention(q, k, v, is_causal=True)

# Quantized Linear Layer
layer = EXL4Linear(in_features=4096, out_features=4096)
layer.load_weights({"weight_q": packed_weights})
out = layer(x)
```

## Metal Kernels

The Metal shaders implement efficient GPU kernels for Apple Silicon:

### GEMV (exl4_gemv.metal)
- `exl4_gemv_4bit`: Main quantized GEMV for decode
- `exl4_gemv_4bit_small`: Optimized for small K dimensions
- `exl4_gemm_4bit`: Batched GEMM using simdgroup_matrix
- `exl4_gemv_bias_silu`: Fused GEMV + bias + SiLU activation

### Hadamard Transform (exl4_hadamard.metal)
- `hadamard_64/128/256`: Various sizes for incoherence processing
- Uses SIMD shuffle for size-32 transforms
- Threadgroup memory for larger sizes

### Normalization (exl4_norm.metal)
- `rms_norm`: Standard RMSNorm for Llama-style models
- `rms_norm_residual`: Fused with residual connection
- `layer_norm`: Full LayerNorm for GPT-style models

### Attention (exl4_attention.metal)
- `attention_decode`: Optimized single-token decode
- `attention_flash`: Flash-style tiled attention
- `attention_paged`: Paged KV cache support

## Running Tests

```bash
cd exllamav4
python tests/test_ops.py
python tests/benchmark.py
```

## Architecture

exllamav4 follows the EXL3/QTIP quantization approach:

1. **Procedural Codebook**: 4-bit codes map to float values via a learned scale
2. **Group Quantization**: Weights grouped (e.g., 128 elements) with per-group scales
3. **Hadamard Transform**: Optional incoherence processing for better quantization
4. **On-the-fly Dequantization**: Weights dequantized during GEMV in GPU

## Model Loading

Load and run HuggingFace models with 4-bit quantization:

```python
from exllamav4 import EXL4Model, TextGenerator, load_tokenizer

# Load model from HuggingFace directory
model = EXL4Model.from_pretrained("./Qwen3-4B", max_seq_len=2048)

# For text generation
tokenizer = load_tokenizer("./Qwen3-4B")
generator = TextGenerator(model, tokenizer)
output = generator.generate("Hello, how are you?", max_tokens=100)
```

### Memory Estimates

| Model     | FP16    | 4-bit   |
|-----------|---------|---------|
| Llama 7B  | 12.5 GB | 3.3 GB  |
| Qwen 14B  | 26.4 GB | 7.7 GB  |

## iOS / Swift Usage

Add the Swift package to your Xcode project:

```swift
import EXL4

// Initialize Metal context
let metal = try EXL4Metal()

// Create quantized linear layer
let linear = try EXL4Linear(metal: metal, inFeatures: 4096, outFeatures: 4096)
linear.loadWeights(weights)

// Run inference
let output = try linear.forward(input: inputBuffer)
```

## TODO

- [x] MLX custom kernel integration
- [x] Model loading from HuggingFace/safetensors
- [x] Swift bindings for iOS
- [ ] Speculative decoding support
- [ ] GGUF format support
- [ ] Pre-quantized model hub

## License

MIT License - See LICENSE file

## Acknowledgments

- [exllamav3](https://github.com/turboderp/exllamav3) by turboderp
- [MLX](https://github.com/ml-explore/mlx) by Apple
- [QTIP](https://arxiv.org/abs/2406.11235) quantization research
