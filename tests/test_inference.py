"""
End-to-end inference tests for exllamav4.

Tests the complete pipeline from model creation to text generation.
"""

import mlx.core as mx
import sys
from pathlib import Path

# Add python directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from exl4_ops import pack_4bit, EXL4Linear
from model_loader import ModelConfig, EXL4Model
from inference import sample_top_p, sample_top_k, quick_benchmark


def create_mini_model() -> EXL4Model:
    """Create a minimal model for testing."""
    # Tiny config for testing
    config = ModelConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        vocab_size=1000,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        model_type="test",
    )

    model = EXL4Model(config)

    # Initialize with random weights
    model.embed_tokens = mx.random.normal((config.vocab_size, config.hidden_size)) * 0.02
    model.norm_weight = mx.ones((config.hidden_size,))

    # Initialize layers
    for layer in model.layers:
        layer.input_layernorm_weight = mx.ones((config.hidden_size,))
        layer.post_attention_layernorm_weight = mx.ones((config.hidden_size,))

        # Attention weights
        for proj in [layer.self_attn.q_proj, layer.self_attn.k_proj,
                     layer.self_attn.v_proj, layer.self_attn.o_proj]:
            weight = mx.random.normal((proj.out_features, proj.in_features)) * 0.02
            proj.load_weights({"weight_q": pack_4bit(weight.astype(mx.float16))})

        # MLP weights
        for proj in [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]:
            weight = mx.random.normal((proj.out_features, proj.in_features)) * 0.02
            proj.load_weights({"weight_q": pack_4bit(weight.astype(mx.float16))})

    # Setup caches
    model.setup_caches(batch_size=1, max_seq_len=256)

    return model


def test_sampling():
    """Test sampling functions."""
    print("Testing sampling functions...")

    # Create logits
    logits = mx.random.normal((1, 1000))

    # Test greedy (temperature=0)
    token = sample_top_p(logits, temperature=0)
    assert token.shape == (1,), f"Expected shape (1,), got {token.shape}"
    assert token.item() == mx.argmax(logits).item(), "Greedy should select argmax"

    # Test top-p sampling
    token = sample_top_p(logits, temperature=1.0, top_p=0.9)
    assert token.shape == (1,), f"Expected shape (1,), got {token.shape}"
    assert 0 <= token.item() < 1000, "Token should be in vocab range"

    # Test top-k sampling
    token = sample_top_k(logits, temperature=1.0, top_k=50)
    assert token.shape == (1,), f"Expected shape (1,), got {token.shape}"
    assert 0 <= token.item() < 1000, "Token should be in vocab range"

    print("  PASSED")
    return True


def test_model_forward():
    """Test model forward pass."""
    print("Testing model forward pass...")

    model = create_mini_model()

    # Single token
    input_ids = mx.array([[42]])
    logits = model(input_ids)
    assert logits.shape == (1, 1, model.config.vocab_size), f"Expected (1, 1, {model.config.vocab_size}), got {logits.shape}"
    print(f"  Single token: {input_ids.shape} -> {logits.shape}")

    # Multiple tokens
    input_ids = mx.array([[1, 2, 3, 4, 5]])
    model.reset_caches()
    logits = model(input_ids)
    assert logits.shape == (1, 5, model.config.vocab_size), f"Expected (1, 5, {model.config.vocab_size}), got {logits.shape}"
    print(f"  Multiple tokens: {input_ids.shape} -> {logits.shape}")

    print("  PASSED")
    return True


def test_autoregressive_generation():
    """Test autoregressive token generation."""
    print("Testing autoregressive generation...")

    model = create_mini_model()

    # Initial prompt
    input_ids = mx.array([[1, 2, 3]])
    model.reset_caches()

    # Process prompt
    logits = model(input_ids)
    assert model.kv_caches[0].seq_len == 3, "KV cache should have 3 tokens"

    # Generate 5 more tokens
    generated = []
    for i in range(5):
        next_logits = logits[:, -1, :]
        next_token = mx.argmax(next_logits, axis=-1)
        generated.append(next_token.item())

        # Feed next token
        input_ids = next_token.reshape(1, 1)
        logits = model(input_ids)

        assert model.kv_caches[0].seq_len == 4 + i, f"KV cache should have {4+i} tokens"

    print(f"  Generated tokens: {generated}")
    print(f"  Final cache length: {model.kv_caches[0].seq_len}")
    print("  PASSED")
    return True


def test_benchmark():
    """Test benchmark function."""
    print("Testing benchmark...")

    model = create_mini_model()

    # Run quick benchmark
    tps = quick_benchmark(model, num_tokens=10)
    print(f"  Decode speed: {tps:.1f} tokens/sec")

    assert tps > 0, "Token generation should be positive"

    print("  PASSED")
    return True


def run_all_tests():
    """Run all inference tests."""
    print("=" * 60)
    print("exllamav4 End-to-End Inference Tests")
    print("=" * 60)
    print()

    tests = [
        test_sampling,
        test_model_forward,
        test_autoregressive_generation,
        test_benchmark,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
