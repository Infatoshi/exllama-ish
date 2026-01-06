"""
exllamav4 - Simple Model (No Quantization)

For testing and development. Uses original fp16/bf16 weights.
"""

import json
import mlx.core as mx
import mlx.nn as nn
from pathlib import Path
from typing import Dict, Optional, Any, List
from dataclasses import dataclass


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
        with open(path) as f:
            return cls.from_dict(json.load(f))


def precompute_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0):
    """Precompute RoPE sin/cos cache."""
    half_dim = head_dim // 2
    freqs = 1.0 / (theta ** (mx.arange(0, half_dim, dtype=mx.float32) / half_dim))
    positions = mx.arange(max_seq_len, dtype=mx.float32)
    angles = positions[:, None] * freqs[None, :]
    cos_cache = mx.cos(angles)
    sin_cache = mx.sin(angles)
    return cos_cache, sin_cache


def apply_rope(x, cos_cache, sin_cache, positions):
    """Apply rotary position embeddings."""
    batch, seq_len, num_heads, head_dim = x.shape
    half_dim = head_dim // 2

    # Gather cos/sin for positions
    cos = cos_cache[positions]  # (batch, seq, half_dim)
    sin = sin_cache[positions]

    # Expand for heads
    cos = cos[:, :, None, :]  # (batch, seq, 1, half_dim)
    sin = sin[:, :, None, :]

    # Split x into two halves
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]

    # Apply rotation
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    return mx.concatenate([out1, out2], axis=-1)


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return (x / rms) * self.weight


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, qkv_bias: bool = True):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5

        # Qwen2 uses bias on QKV, Llama doesn't
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def __call__(self, x, cos_cache, sin_cache, positions, mask=None, cache=None):
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        # Apply RoPE
        q = apply_rope(q, cos_cache, sin_cache, positions)
        k = apply_rope(k, cos_cache, sin_cache, positions)

        # Update cache (store BEFORE GQA expansion)
        if cache is not None:
            k_cache, v_cache = cache
            k = mx.concatenate([k_cache, k], axis=1)
            v = mx.concatenate([v_cache, v], axis=1)

        # Store cache before GQA expansion
        new_cache = (k, v)

        # Expand KV for GQA
        if self.num_kv_heads < self.num_heads:
            n_rep = self.num_heads // self.num_kv_heads
            k_expanded = mx.repeat(k, n_rep, axis=2)
            v_expanded = mx.repeat(v, n_rep, axis=2)
        else:
            k_expanded = k
            v_expanded = v

        # Attention
        q = q.transpose(0, 2, 1, 3)  # (batch, heads, seq, dim)
        k_expanded = k_expanded.transpose(0, 2, 1, 3)
        v_expanded = v_expanded.transpose(0, 2, 1, 3)

        scores = (q @ k_expanded.transpose(0, 1, 3, 2)) * self.scale

        if mask is not None:
            scores = scores + mask

        attn = mx.softmax(scores, axis=-1)
        out = attn @ v_expanded

        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
        return self.o_proj(out), new_cache


class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def __call__(self, x, cos_cache, sin_cache, positions, mask=None, cache=None):
        r = x
        x = self.input_layernorm(x)
        x, cache = self.self_attn(x, cos_cache, sin_cache, positions, mask, cache)
        x = r + x

        r = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = r + x

        return x, cache


class SimpleModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.lm_head = None

        # RoPE cache (use underscore to exclude from parameters)
        self._cos_cache, self._sin_cache = precompute_rope_cache(
            config.max_position_embeddings, config.head_dim, config.rope_theta
        )

    def __call__(self, input_ids, positions=None, cache=None):
        batch, seq_len = input_ids.shape

        if positions is None:
            if cache is not None and cache[0] is not None:
                start = cache[0][0].shape[1]
                positions = mx.arange(start, start + seq_len)[None, :]
            else:
                positions = mx.arange(seq_len)[None, :]
            positions = mx.broadcast_to(positions, (batch, seq_len))

        x = self.embed_tokens(input_ids)

        # Causal mask
        if seq_len > 1:
            mask = mx.triu(mx.full((seq_len, seq_len), float("-inf")), k=1)
            if cache is not None and cache[0] is not None:
                cache_len = cache[0][0].shape[1]
                mask = mx.concatenate([mx.zeros((seq_len, cache_len)), mask], axis=1)
            mask = mask[None, None, :, :]
        else:
            mask = None

        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache else None
            x, layer_cache = layer(x, self._cos_cache, self._sin_cache, positions, mask, layer_cache)
            new_cache.append(layer_cache)

        x = self.norm(x)

        if self.lm_head is not None:
            logits = self.lm_head(x)
        else:
            logits = x @ self.embed_tokens.weight.T

        return logits, new_cache

    @classmethod
    def from_pretrained(cls, model_path: str) -> "SimpleModel":
        path = Path(model_path)

        # Load config
        config = ModelConfig.from_json(path / "config.json")
        print(f"Model: {config.model_type}, {config.hidden_size}d, {config.num_hidden_layers}L")

        # Create model
        model = cls(config)

        # Load weights
        weights = {}
        for sf in sorted(path.glob("*.safetensors")):
            print(f"Loading {sf.name}...")
            weights.update(mx.load(str(sf)))

        # Map HuggingFace names to our names
        new_weights = {}
        for k, v in weights.items():
            # Remove "model." prefix if present
            new_k = k.replace("model.", "")
            new_weights[new_k] = v

        model.load_weights(list(new_weights.items()))
        mx.eval(model.parameters())

        return model


def generate(model, tokenizer, prompt: str, max_tokens: int = 100, temperature: float = 0.7):
    """Generate text from prompt."""
    input_ids = tokenizer.encode(prompt, return_tensors="np")
    input_ids = mx.array(input_ids)

    cache = None
    generated = []

    # Process prompt
    logits, cache = model(input_ids)
    next_logits = logits[:, -1, :]

    for _ in range(max_tokens):
        # Sample
        if temperature == 0:
            next_token = mx.argmax(next_logits, axis=-1)
        else:
            next_logits = next_logits / temperature
            probs = mx.softmax(next_logits, axis=-1)
            next_token = mx.random.categorical(probs)

        token_id = next_token.item()
        generated.append(token_id)

        # Check for EOS
        if token_id == tokenizer.eos_token_id:
            break

        # Next step
        input_ids = next_token.reshape(1, 1)
        logits, cache = model(input_ids, cache=cache)
        next_logits = logits[:, -1, :]
        mx.eval(next_logits)

    return tokenizer.decode(generated)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python simple_model.py <model_path> [prompt]")
        sys.exit(1)

    model_path = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 else "Hello, how are you?"

    print(f"Loading {model_path}...")
    model = SimpleModel.from_pretrained(model_path)

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        print(f"\nPrompt: {prompt}")
        print("Generating...")
        output = generate(model, tokenizer, prompt, max_tokens=100, temperature=0.7)
        print(f"\nOutput: {output}")
    except ImportError:
        print("Install transformers for tokenizer: pip install transformers")
