#!/bin/bash
# Demo script to start vLLM (CPU mode) server.
# Note: The vLLM server typically serves HuggingFace format models.
# If "gemma4:e4b" is a specific local model from Ollama (e.g. GGUF format),
# you must either provide the path to the GGUF file or ensure it's
# compatible with vLLM.
#
# Examples:
# MODEL_NAME="google/gemma-2b-it" (HuggingFace)
# MODEL_NAME="./path/to/model.gguf" (Local GGUF)

MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"

echo "Starting vLLM CPU server for model $MODEL_NAME..."
echo "Ensure you have installed vllm-cpu."
echo "Running: python -m vllm.entrypoints.openai.api_server --model $MODEL_NAME --port 8000"

python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_NAME \
    --port 8000 \
    --trust-remote-code \
    --chat-template chat_template.jinja \
    --max-model-len 8192
