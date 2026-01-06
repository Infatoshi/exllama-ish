"""
exllamav4 - Model Loading from HuggingFace/Safetensors

Supports loading and quantizing models to EXL4 format.
"""

import json
import mlx.core as mx
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple
from dataclasses import dataclass

try:
    from .exl4_ops import (
        pack_4bit,
        dequantize_4bit,
        rms_norm,
        scaled_dot_product_attention,
        precompute_rope_cache,
        apply_rope,
        EXL4Linear,
        KVCache,
    )
except ImportError:
    # Direct import for running as script
    from exl4_ops import (
        pack_4bit,
        dequantize_4bit,
        rms_norm,
        scaled_dot_product_attention,
        precompute_rope_cache,
        apply_rope,
        EXL4Linear,
        KVCache,
    )


@dataclass
class ModelConfig:
    """Model configuration."""
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    model_type: str

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        """Create config from HuggingFace config dict."""
        # Handle different model types
        hidden_size = d.get("hidden_size", 4096)
        num_heads = d.get("num_attention_heads", 32)
        head_dim = d.get("head_dim", hidden_size // num_heads)

        return cls(
            hidden_size=hidden_size,
            intermediate_size=d.get("intermediate_size", 11008),
            num_hidden_layers=d.get("num_hidden_layers", 32),
            num_attention_heads=num_heads,
            num_key_value_heads=d.get("num_key_value_heads", num_heads),
            head_dim=head_dim,
            vocab_size=d.get("vocab_size", 32000),
            max_position_embeddings=d.get("max_position_embeddings", 4096),
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=d.get("rope_theta", 10000.0),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            model_type=d.get("model_type", "llama"),
        )

    @classmethod
    def from_json(cls, path: Path) -> "ModelConfig":
        """Load config from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def load_safetensors(path: Path) -> Dict[str, mx.array]:
    """Load weights from safetensors file."""
    # MLX natively loads safetensors and handles bfloat16
    return mx.load(str(path))


def load_model_weights(model_path: Path) -> Dict[str, mx.array]:
    """Load all weights from a model directory."""
    weights = {}

    # Find all safetensors files
    safetensor_files = sorted(model_path.glob("*.safetensors"))

    if not safetensor_files:
        # Try .bin files (pytorch format)
        bin_files = sorted(model_path.glob("*.bin"))
        if bin_files:
            raise NotImplementedError(
                "PyTorch .bin files not supported. Convert to safetensors first."
            )
        raise FileNotFoundError(f"No weight files found in {model_path}")

    print(f"Loading {len(safetensor_files)} safetensor file(s)...")
    for sf_path in safetensor_files:
        print(f"  Loading {sf_path.name}...")
        file_weights = load_safetensors(sf_path)
        weights.update(file_weights)

    print(f"Loaded {len(weights)} tensors")
    return weights


class EXL4Attention:
    """Multi-head attention with quantized projections."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size

        # Quantized projections
        self.q_proj = EXL4Linear(config.hidden_size, self.num_heads * self.head_dim)
        self.k_proj = EXL4Linear(config.hidden_size, self.num_kv_heads * self.head_dim)
        self.v_proj = EXL4Linear(config.hidden_size, self.num_kv_heads * self.head_dim)
        self.o_proj = EXL4Linear(self.num_heads * self.head_dim, config.hidden_size)

        # RoPE cache
        self.cos_cache: Optional[mx.array] = None
        self.sin_cache: Optional[mx.array] = None

    def setup_rope(self, max_seq_len: int):
        """Setup RoPE cache."""
        self.cos_cache, self.sin_cache = precompute_rope_cache(
            max_seq_len, self.head_dim, self.config.rope_theta
        )

    def __call__(
        self,
        hidden_states: mx.array,
        positions: mx.array,
        kv_cache: Optional[KVCache] = None,
        attention_mask: Optional[mx.array] = None,
    ) -> mx.array:
        batch, seq_len = hidden_states.shape[:2]

        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape for attention
        q = q.reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        # Apply RoPE
        if self.cos_cache is not None:
            q = apply_rope(q, self.cos_cache, self.sin_cache, positions)
            k = apply_rope(k, self.cos_cache, self.sin_cache, positions)

        # Update KV cache
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, positions)

        # Expand KV heads for GQA
        if self.num_kv_heads < self.num_heads:
            repeat_factor = self.num_heads // self.num_kv_heads
            k = mx.repeat(k, repeat_factor, axis=2)
            v = mx.repeat(v, repeat_factor, axis=2)

        # Attention
        is_causal = kv_cache is None or kv_cache.seq_len == seq_len
        attn_out = scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        # Reshape and project output
        attn_out = attn_out.reshape(batch, seq_len, -1)
        return self.o_proj(attn_out)

    def load_weights(self, weights: Dict[str, mx.array], prefix: str):
        """Load weights from state dict."""
        self.q_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.q_proj.weight"].astype(mx.float16))
        })
        self.k_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.k_proj.weight"].astype(mx.float16))
        })
        self.v_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.v_proj.weight"].astype(mx.float16))
        })
        self.o_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.o_proj.weight"].astype(mx.float16))
        })


def silu(x: mx.array) -> mx.array:
    """SiLU/Swish activation: x * sigmoid(x)"""
    return x * mx.sigmoid(x)


class EXL4MLP:
    """MLP with quantized projections (Llama-style with SiLU gating)."""

    def __init__(self, config: ModelConfig):
        self.gate_proj = EXL4Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = EXL4Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = EXL4Linear(config.intermediate_size, config.hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        gate = silu(self.gate_proj(x))  # SiLU activation on gate
        up = self.up_proj(x)
        return self.down_proj(gate * up)

    def load_weights(self, weights: Dict[str, mx.array], prefix: str):
        """Load weights from state dict."""
        self.gate_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.gate_proj.weight"].astype(mx.float16))
        })
        self.up_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.up_proj.weight"].astype(mx.float16))
        })
        self.down_proj.load_weights({
            "weight_q": pack_4bit(weights[f"{prefix}.down_proj.weight"].astype(mx.float16))
        })


class EXL4TransformerLayer:
    """Single transformer layer."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        self.config = config
        self.layer_idx = layer_idx

        self.input_layernorm_weight: Optional[mx.array] = None
        self.post_attention_layernorm_weight: Optional[mx.array] = None

        self.self_attn = EXL4Attention(config, layer_idx)
        self.mlp = EXL4MLP(config)

    def __call__(
        self,
        hidden_states: mx.array,
        positions: mx.array,
        kv_cache: Optional[KVCache] = None,
        attention_mask: Optional[mx.array] = None,
    ) -> mx.array:
        # Self attention with residual
        residual = hidden_states
        hidden_states = rms_norm(
            hidden_states, self.input_layernorm_weight, self.config.rms_norm_eps
        )
        hidden_states = self.self_attn(hidden_states, positions, kv_cache, attention_mask)
        hidden_states = residual + hidden_states

        # MLP with residual
        residual = hidden_states
        hidden_states = rms_norm(
            hidden_states, self.post_attention_layernorm_weight, self.config.rms_norm_eps
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states

    def load_weights(self, weights: Dict[str, mx.array], prefix: str):
        """Load weights from state dict."""
        self.input_layernorm_weight = weights[f"{prefix}.input_layernorm.weight"]
        self.post_attention_layernorm_weight = weights[f"{prefix}.post_attention_layernorm.weight"]
        self.self_attn.load_weights(weights, f"{prefix}.self_attn")
        self.mlp.load_weights(weights, f"{prefix}.mlp")


class EXL4Model:
    """Complete EXL4 quantized model."""

    def __init__(self, config: ModelConfig):
        self.config = config

        # Embeddings (not quantized)
        self.embed_tokens: Optional[mx.array] = None
        self.norm_weight: Optional[mx.array] = None

        # Transformer layers
        self.layers = [
            EXL4TransformerLayer(config, i)
            for i in range(config.num_hidden_layers)
        ]

        # LM head (quantized)
        if not config.tie_word_embeddings:
            self.lm_head = EXL4Linear(config.hidden_size, config.vocab_size)
        else:
            self.lm_head = None

        # KV caches for inference
        self.kv_caches: Optional[List[KVCache]] = None

    def setup_caches(self, batch_size: int, max_seq_len: int):
        """Setup KV caches for inference."""
        self.kv_caches = [
            KVCache(
                batch_size,
                max_seq_len,
                self.config.num_key_value_heads,
                self.config.head_dim,
            )
            for _ in range(self.config.num_hidden_layers)
        ]

        # Setup RoPE for all attention layers
        for layer in self.layers:
            layer.self_attn.setup_rope(max_seq_len)

    def reset_caches(self):
        """Reset KV caches."""
        if self.kv_caches:
            for cache in self.kv_caches:
                cache.reset()

    def __call__(
        self,
        input_ids: mx.array,
        positions: Optional[mx.array] = None,
        use_cache: bool = True,
    ) -> mx.array:
        batch, seq_len = input_ids.shape

        # Default positions
        if positions is None:
            if use_cache and self.kv_caches and self.kv_caches[0].seq_len > 0:
                # Continue from cache
                start_pos = self.kv_caches[0].seq_len
                positions = mx.arange(start_pos, start_pos + seq_len)[None, :]
                positions = mx.broadcast_to(positions, (batch, seq_len))
            else:
                positions = mx.tile(mx.arange(seq_len)[None, :], (batch, 1))

        # Embed tokens
        hidden_states = self.embed_tokens[input_ids]

        # Transformer layers
        for i, layer in enumerate(self.layers):
            cache = self.kv_caches[i] if use_cache and self.kv_caches else None
            hidden_states = layer(hidden_states, positions, cache)

        # Final norm
        hidden_states = rms_norm(hidden_states, self.norm_weight, self.config.rms_norm_eps)

        # LM head
        if self.lm_head is not None:
            logits = self.lm_head(hidden_states)
        else:
            # Tied embeddings
            logits = hidden_states @ self.embed_tokens.T

        return logits

    def load_weights(self, weights: Dict[str, mx.array]):
        """Load weights from state dict."""
        print("Loading model weights...")

        # Embeddings
        self.embed_tokens = weights.get(
            "model.embed_tokens.weight",
            weights.get("embed_tokens.weight")
        )
        self.norm_weight = weights.get(
            "model.norm.weight",
            weights.get("norm.weight")
        )

        # Layers
        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}"
            layer.load_weights(weights, prefix)
            if (i + 1) % 8 == 0:
                print(f"  Loaded {i + 1}/{len(self.layers)} layers")

        # LM head
        if self.lm_head is not None:
            lm_weight = weights.get("lm_head.weight")
            if lm_weight is not None:
                self.lm_head.load_weights({
                    "weight_q": pack_4bit(lm_weight.astype(mx.float16))
                })

        print("Model loaded!")

    @classmethod
    def from_pretrained(cls, model_path: str, max_seq_len: int = 2048) -> "EXL4Model":
        """Load a model from a HuggingFace directory."""
        path = Path(model_path)

        # Load config
        config_path = path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"config.json not found in {path}")
        config = ModelConfig.from_json(config_path)
        print(f"Model type: {config.model_type}")
        print(f"Hidden size: {config.hidden_size}")
        print(f"Layers: {config.num_hidden_layers}")
        print(f"Heads: {config.num_attention_heads} (KV: {config.num_key_value_heads})")

        # Create model
        model = cls(config)

        # Load weights
        weights = load_model_weights(path)
        model.load_weights(weights)

        # Setup caches
        model.setup_caches(batch_size=1, max_seq_len=max_seq_len)

        return model


def estimate_model_size(config: ModelConfig) -> Tuple[float, float]:
    """Estimate model size in GB (fp16 vs 4-bit)."""
    # Count parameters
    embed_params = config.vocab_size * config.hidden_size
    norm_params = config.hidden_size * 2 * config.num_hidden_layers  # 2 norms per layer
    final_norm_params = config.hidden_size

    # Attention params per layer
    q_params = config.hidden_size * config.num_attention_heads * config.head_dim
    k_params = config.hidden_size * config.num_key_value_heads * config.head_dim
    v_params = config.hidden_size * config.num_key_value_heads * config.head_dim
    o_params = config.num_attention_heads * config.head_dim * config.hidden_size
    attn_params = (q_params + k_params + v_params + o_params) * config.num_hidden_layers

    # MLP params per layer
    gate_params = config.hidden_size * config.intermediate_size
    up_params = config.hidden_size * config.intermediate_size
    down_params = config.intermediate_size * config.hidden_size
    mlp_params = (gate_params + up_params + down_params) * config.num_hidden_layers

    # LM head
    lm_head_params = 0 if config.tie_word_embeddings else config.hidden_size * config.vocab_size

    total_params = embed_params + norm_params + final_norm_params + attn_params + mlp_params + lm_head_params

    fp16_gb = total_params * 2 / (1024**3)  # 2 bytes per fp16
    q4_gb = (
        embed_params * 2 +  # embeddings stay fp16
        norm_params * 2 +   # norms stay fp16
        final_norm_params * 2 +
        (attn_params + mlp_params + lm_head_params) * 0.5  # 4-bit = 0.5 bytes
    ) / (1024**3)

    return fp16_gb, q4_gb


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python model_loader.py <model_path>")
        print("\nExample model size estimates:")

        # Llama 7B config
        llama7b = ModelConfig(
            hidden_size=4096,
            intermediate_size=11008,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=32,
            head_dim=128,
            vocab_size=32000,
            max_position_embeddings=4096,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            model_type="llama",
        )
        fp16, q4 = estimate_model_size(llama7b)
        print(f"\nLlama 7B: {fp16:.2f} GB (fp16) -> {q4:.2f} GB (4-bit)")

        # Qwen 14B config
        qwen14b = ModelConfig(
            hidden_size=5120,
            intermediate_size=13696,
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=40,
            head_dim=128,
            vocab_size=152064,
            max_position_embeddings=32768,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            model_type="qwen2",
        )
        fp16, q4 = estimate_model_size(qwen14b)
        print(f"Qwen 14B: {fp16:.2f} GB (fp16) -> {q4:.2f} GB (4-bit)")

    else:
        model_path = sys.argv[1]
        print(f"Loading model from: {model_path}")
        model = EXL4Model.from_pretrained(model_path)

        # Test forward pass
        print("\nTesting forward pass...")
        input_ids = mx.array([[1, 2, 3, 4, 5]])
        logits = model(input_ids)
        print(f"Input shape: {input_ids.shape}")
        print(f"Output shape: {logits.shape}")
        print("Forward pass successful!")
