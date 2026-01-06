"""Check weight names in model"""
import mlx.core as mx
import json
from pathlib import Path

path = Path("./models/Qwen2.5-0.5B")
weights = mx.load(str(path / "model.safetensors"))

# Check for specific keys
print("Looking for lm_head and norm:")
for k in weights.keys():
    if 'lm_head' in k or 'norm' in k.split('.')[-2:]:
        print(f"  {k}: {weights[k].shape}")

# Check config
with open(path / "config.json") as f:
    config = json.load(f)
print(f"\ntie_word_embeddings: {config.get('tie_word_embeddings', 'not set')}")
