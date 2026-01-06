#!/bin/bash
cd "$(dirname "$0")"
uv run python python/simple_model.py ./models/Qwen2.5-0.5B "What is the capital of France?"
