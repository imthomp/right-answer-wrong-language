import os
from huggingface_hub import snapshot_download, login
from datasets import load_dataset
import transformers

# 1. Authenticate
# This will prompt you for your token if not already logged in
print("--- AUTHENTICATION ---")
login(add_to_git_credential=False)

# 2. Configuration
MODELS = [
    "meta-llama/Meta-Llama-3-8B",
    "google/gemma-7b",
    "mistralai/Mistral-7B-v0.1"
]

# 3. Download Models
print("\n--- DOWNLOADING MODELS ---")
for model_id in MODELS:
    print(f"Downloading {model_id}...")
    # This downloads the model to your ~/.cache/huggingface folder
    snapshot_download(repo_id=model_id)
    print(f"✓ {model_id} cached.")

# 4. Download and Process Data (SQuAD)
print("\n--- PREPARING DATA ---")
NUM_TRAIN = 5000
NUM_TEST = 500

print("Downloading SQuAD...")
squad = load_dataset("squad", split="train") 
squad_val = load_dataset("squad", split="validation")

print(f"Slicing data ({NUM_TRAIN} train, {NUM_TEST} test)...")
train_slice = squad.shuffle(seed=42).select(range(NUM_TRAIN))
test_slice = squad_val.shuffle(seed=42).select(range(NUM_TEST))

os.makedirs("data", exist_ok=True)
train_slice.save_to_disk("./data/train")
test_slice.save_to_disk("./data/test")
print("✓ Data saved to ./data/ folder.")

print("\nAll downloads complete. You are ready to submit the SLURM job.")