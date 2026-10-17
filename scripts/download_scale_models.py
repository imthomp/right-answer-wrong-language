"""Download models for the at-scale lm-evaluation-harness study."""
import os, sys
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("HF_TOKEN_PATH", os.path.expanduser("~/.cache/huggingface/token"))  # token lives in the default HF home
ONLY = set(sys.argv[1:])
from huggingface_hub import snapshot_download

MODELS = [
    "meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B",
    "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B", "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B", "google/gemma-2-2b", "google/gemma-2-2b-it", "google/gemma-2-9b", "google/gemma-2-9b-it",
    "google/gemma-3-4b-it", "google/gemma-3-12b-it", "mistralai/Mistral-7B-v0.3",
    "mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-Nemo-Instruct-2407",
    "microsoft/Phi-3.5-mini-instruct", "microsoft/Phi-4-mini-instruct", "CohereLabs/aya-expanse-8b",
    "allenai/OLMo-2-1124-7B-Instruct",
]
# Gao et al. (2025) reproduction: rest of their Qwen-2.5 size series and DeepSeek-V2-Lite. No *.py files:
# vLLM runs these with its native implementations (trust_remote_code stays off).
XMRC_MODELS = [
    "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-32B", "Qwen/Qwen2.5-32B-Instruct",
    "Qwen/Qwen2.5-72B", "Qwen/Qwen2.5-72B-Instruct", "deepseek-ai/DeepSeek-V2-Lite", "deepseek-ai/DeepSeek-V2-Lite-Chat",
]
for m in MODELS + XMRC_MODELS:
    if ONLY and m not in ONLY:
        continue
    code = ["*.py"] if m in MODELS else []
    try:
        snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.jinja"] + code,
                          ignore_patterns=["consolidated*", "original/*"])
        print("done", m, flush=True)
    except Exception as e:
        print("FAILED", m, type(e).__name__, str(e)[:150], flush=True)
print("ALL DONE", flush=True)
