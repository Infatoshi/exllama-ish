"""Check model parameter names"""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import sys
sys.path.insert(0, 'python')
from simple_model import SimpleModel, ModelConfig
from pathlib import Path

path = Path("./models/Qwen2.5-0.5B")
config = ModelConfig.from_json(path / "config.json")
print(f"Config: hidden={config.hidden_size}, heads={config.num_attention_heads}, kv_heads={config.num_key_value_heads}, head_dim={config.head_dim}")

model = SimpleModel(config)

print("\nModel parameter names:")
params = tree_flatten(model.parameters())
for k, v in params[:30]:
    print(f"  {k}: {v.shape}")
print(f"... and {len(params) - 30} more")
