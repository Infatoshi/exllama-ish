"""Debug model loading and inference"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import sys
sys.path.insert(0, 'python')
from simple_model import SimpleModel, ModelConfig
from pathlib import Path

path = Path("./models/Qwen2.5-0.5B")

# Load model
print("Loading model...")
model = SimpleModel.from_pretrained(str(path))

# Check a few weights
params = dict(tree_flatten(model.parameters()))
print("\nSample weight values:")
print(f"  embed_tokens.weight[0,:5]: {params['embed_tokens.weight'][0,:5]}")
print(f"  layers.0.self_attn.q_proj.weight[0,:5]: {params['layers.0.self_attn.q_proj.weight'][0,:5]}")
print(f"  norm.weight[:5]: {params['norm.weight'][:5]}")

# Test forward pass with simple input
print("\nTesting forward pass...")
input_ids = mx.array([[1, 2, 3]])
logits, _ = model(input_ids)
print(f"  Input shape: {input_ids.shape}")
print(f"  Logits shape: {logits.shape}")
print(f"  Logits[0,0,:10]: {logits[0,0,:10]}")
print(f"  Logits min/max: {logits.min().item():.4f} / {logits.max().item():.4f}")

# Check if logits look reasonable
probs = mx.softmax(logits[0, -1, :], axis=-1)
top_idx = mx.argmax(probs).item()
top_prob = probs[top_idx].item()
print(f"  Top token: {top_idx} with prob {top_prob:.4f}")
