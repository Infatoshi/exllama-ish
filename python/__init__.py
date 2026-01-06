"""
exllamav4 - Apple Silicon port of exllamav3
Efficient quantized LLM inference using Metal and MLX
"""

from .exl4_ops import (
    # Quantization
    pack_4bit,
    dequantize_4bit,
    CODEBOOK_SCALE,

    # Normalization
    rms_norm,
    rms_norm_residual,

    # Position embeddings
    precompute_rope_cache,
    apply_rope,

    # Hadamard transform
    hadamard_transform,

    # Attention
    scaled_dot_product_attention,
    KVCache,

    # Linear layer
    EXL4Linear,

    # Model loading
    load_exl4_weights,
    load_metal_kernel,
    METAL_PATH,
)

from .model_loader import (
    EXL4Model,
    ModelConfig,
    load_model_weights,
    load_safetensors,
    estimate_model_size,
)

from .inference import (
    TextGenerator,
    sample_top_p,
    sample_top_k,
    load_tokenizer,
    quick_benchmark,
)

__version__ = "0.1.0"
__all__ = [
    # Core ops
    "pack_4bit",
    "dequantize_4bit",
    "CODEBOOK_SCALE",
    "rms_norm",
    "rms_norm_residual",
    "precompute_rope_cache",
    "apply_rope",
    "hadamard_transform",
    "scaled_dot_product_attention",
    "KVCache",
    "EXL4Linear",
    "load_exl4_weights",
    "load_metal_kernel",
    "METAL_PATH",
    # Model loading
    "EXL4Model",
    "ModelConfig",
    "load_model_weights",
    "load_safetensors",
    "estimate_model_size",
    # Inference
    "TextGenerator",
    "sample_top_p",
    "sample_top_k",
    "load_tokenizer",
    "quick_benchmark",
]
