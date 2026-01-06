"""Test generation WITH KV cache"""
import mlx.core as mx
import sys
sys.path.insert(0, 'python')
from simple_model import SimpleModel
from pathlib import Path

path = Path("./models/Qwen2.5-0.5B")

# Load model
print("Loading model...")
model = SimpleModel.from_pretrained(str(path))

# Load tokenizer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)

# Use chat template for instruct model
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"\nFormatted prompt:\n{prompt}\n")

# Encode
input_ids = tokenizer.encode(prompt, return_tensors="np")
input_ids = mx.array(input_ids)
print(f"Input tokens: {len(input_ids[0])}")

# Generate WITH cache (efficient)
print("\nGenerating WITH cache...")
cache = None
generated = []

# First pass: process entire prompt
logits, cache = model(input_ids, cache=None)
next_logits = logits[:, -1, :]

for i in range(50):
    # Greedy for debugging
    next_token = mx.argmax(next_logits, axis=-1)
    token_id = next_token.item()

    print(f"  {i}: {token_id} = '{tokenizer.decode([token_id])}'")

    generated.append(token_id)

    # Check for stop
    if token_id == tokenizer.eos_token_id:
        break
    if token_id in [151645, 151643]:  # Qwen special tokens
        break

    # Next step with cache (only process new token)
    next_input = next_token.reshape(1, 1)
    logits, cache = model(next_input, cache=cache)
    next_logits = logits[:, -1, :]
    mx.eval(next_logits)

print(f"\nOutput:\n{tokenizer.decode(generated, skip_special_tokens=True)}")
