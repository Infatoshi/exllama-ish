"""
exllamav4 - Text Generation Inference

Provides high-level API for text generation with EXL4 quantized models.
"""

from __future__ import annotations

import mlx.core as mx
from typing import Optional, List, Generator, Union
from pathlib import Path

try:
    from .model_loader import EXL4Model, ModelConfig
except ImportError:
    # Direct import for running as script
    from model_loader import EXL4Model, ModelConfig


def sample_top_p(logits: mx.array, temperature: float = 1.0, top_p: float = 0.9) -> mx.array:
    """Sample from logits using top-p (nucleus) sampling."""
    if temperature == 0:
        return mx.argmax(logits, axis=-1)

    # Apply temperature
    logits = logits / temperature

    # Softmax
    probs = mx.softmax(logits, axis=-1)

    # Sort probabilities descending
    sorted_indices = mx.argsort(-probs, axis=-1)
    sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)

    # Cumulative probabilities
    cumsum_probs = mx.cumsum(sorted_probs, axis=-1)

    # Find cutoff index for top_p
    # Create mask for tokens within top_p
    mask = cumsum_probs <= top_p

    # Always include at least one token
    mask = mx.concatenate([mx.ones_like(mask[..., :1]), mask[..., :-1]], axis=-1)

    # Zero out probabilities outside top_p
    sorted_probs = sorted_probs * mask

    # Renormalize
    sorted_probs = sorted_probs / mx.sum(sorted_probs, axis=-1, keepdims=True)

    # Sample from the filtered distribution
    # Use categorical sampling via random uniform + cumsum
    u = mx.random.uniform(shape=sorted_probs.shape[:-1] + (1,))
    cumsum = mx.cumsum(sorted_probs, axis=-1)
    selected_idx = mx.sum(cumsum < u, axis=-1)

    # Get the actual token ID from sorted indices
    selected_idx = mx.clip(selected_idx, 0, sorted_indices.shape[-1] - 1)
    token = mx.take_along_axis(
        sorted_indices,
        selected_idx[..., None],
        axis=-1
    ).squeeze(-1)

    return token


def sample_top_k(logits: mx.array, temperature: float = 1.0, top_k: int = 50) -> mx.array:
    """Sample from logits using top-k sampling."""
    if temperature == 0:
        return mx.argmax(logits, axis=-1)

    # Apply temperature
    logits = logits / temperature

    # Get top-k logits
    vocab_size = logits.shape[-1]
    k = min(top_k, vocab_size)

    # Get top-k indices and values
    top_k_indices = mx.argsort(-logits, axis=-1)[..., :k]
    top_k_logits = mx.take_along_axis(logits, top_k_indices, axis=-1)

    # Softmax over top-k
    top_k_probs = mx.softmax(top_k_logits, axis=-1)

    # Sample from top-k
    u = mx.random.uniform(shape=top_k_probs.shape[:-1] + (1,))
    cumsum = mx.cumsum(top_k_probs, axis=-1)
    selected_idx = mx.sum(cumsum < u, axis=-1)
    selected_idx = mx.clip(selected_idx, 0, k - 1)

    # Get the actual token ID
    token = mx.take_along_axis(
        top_k_indices,
        selected_idx[..., None],
        axis=-1
    ).squeeze(-1)

    return token


class TextGenerator:
    """High-level text generation with EXL4 models."""

    def __init__(
        self,
        model: EXL4Model,
        tokenizer=None,
        max_seq_len: int = 2048,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # Ensure caches are setup
        if model.kv_caches is None:
            model.setup_caches(batch_size=1, max_seq_len=max_seq_len)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        stop_tokens: Optional[List[int]] = None,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        """
        Generate text from a prompt.

        Args:
            prompt: Input text prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy)
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling k value
            stop_tokens: Token IDs that end generation
            stream: If True, yield tokens as they're generated

        Returns:
            Generated text (or generator if stream=True)
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer required for text generation")

        # Encode prompt
        input_ids = self.tokenizer.encode(prompt)
        input_ids = mx.array([input_ids])

        # Reset caches
        self.model.reset_caches()

        # Stop tokens
        if stop_tokens is None:
            stop_tokens = [
                self.tokenizer.eos_token_id,
                self.tokenizer.encode("<|endoftext|>")[-1] if hasattr(self.tokenizer, 'encode') else None,
            ]
            stop_tokens = [t for t in stop_tokens if t is not None]

        def generate_tokens():
            nonlocal input_ids
            generated_tokens = []

            # Process prompt
            logits = self.model(input_ids)
            next_logits = logits[:, -1, :]

            for _ in range(max_tokens):
                # Sample next token
                if top_p < 1.0:
                    next_token = sample_top_p(next_logits, temperature, top_p)
                else:
                    next_token = sample_top_k(next_logits, temperature, top_k)

                next_token = next_token.item()
                generated_tokens.append(next_token)

                # Check for stop token
                if next_token in stop_tokens:
                    break

                # Decode and yield if streaming
                if stream:
                    token_str = self.tokenizer.decode([next_token])
                    yield token_str

                # Prepare for next iteration
                input_ids = mx.array([[next_token]])
                logits = self.model(input_ids)
                next_logits = logits[:, -1, :]

            # Return full generated text if not streaming
            if not stream:
                yield self.tokenizer.decode(generated_tokens)

        if stream:
            return generate_tokens()
        else:
            return next(generate_tokens())

    def generate_from_ids(
        self,
        input_ids: mx.array,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> List[int]:
        """
        Generate tokens from input IDs without tokenizer.

        Args:
            input_ids: Input token IDs (batch, seq)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold

        Returns:
            List of generated token IDs
        """
        # Reset caches
        self.model.reset_caches()

        generated_tokens = []

        # Process prompt
        logits = self.model(input_ids)
        next_logits = logits[:, -1, :]

        for _ in range(max_tokens):
            # Sample next token
            next_token = sample_top_p(next_logits, temperature, top_p)
            next_token_id = next_token.item()
            generated_tokens.append(next_token_id)

            # Prepare for next iteration
            input_ids = mx.array([[next_token_id]])
            logits = self.model(input_ids)
            next_logits = logits[:, -1, :]
            mx.eval(next_logits)  # Force evaluation for timing

        return generated_tokens


def load_tokenizer(model_path: str):
    """Load tokenizer from model directory."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except ImportError:
        print("Warning: transformers not installed. Install with: pip install transformers")
        return None


def quick_benchmark(model: EXL4Model, num_tokens: int = 100) -> float:
    """Quick benchmark to measure tokens/second."""
    import time

    # Warmup
    input_ids = mx.array([[1, 2, 3, 4, 5]])
    model.reset_caches()
    logits = model(input_ids)
    mx.eval(logits)

    # Benchmark decode speed
    model.reset_caches()
    logits = model(input_ids)
    mx.eval(logits)

    start = time.perf_counter()
    for i in range(num_tokens):
        next_token = mx.argmax(logits[:, -1, :], axis=-1)
        input_ids = next_token.reshape(1, 1)
        logits = model(input_ids)
        mx.eval(logits)
    elapsed = time.perf_counter() - start

    tokens_per_sec = num_tokens / elapsed
    return tokens_per_sec


if __name__ == "__main__":
    import sys

    print("EXL4 Inference Module")
    print("=" * 50)

    if len(sys.argv) < 2:
        print("\nUsage: python inference.py <model_path> [prompt]")
        print("\nExample:")
        print("  python inference.py ./Qwen3-4B-EXL4 'Hello, how are you?'")
    else:
        model_path = sys.argv[1]
        prompt = sys.argv[2] if len(sys.argv) > 2 else "Once upon a time"

        print(f"\nLoading model from: {model_path}")
        model = EXL4Model.from_pretrained(model_path)

        # Try to load tokenizer
        tokenizer = load_tokenizer(model_path)

        if tokenizer:
            generator = TextGenerator(model, tokenizer)
            print(f"\nPrompt: {prompt}")
            print("\nGenerating...")
            output = generator.generate(prompt, max_tokens=100, temperature=0.7)
            print(f"\nOutput: {output}")
        else:
            print("\nNo tokenizer available. Running benchmark...")
            tps = quick_benchmark(model, num_tokens=50)
            print(f"\nDecode speed: {tps:.1f} tokens/sec")
