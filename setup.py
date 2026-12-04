import os
from huggingface_hub import snapshot_download, login
from datasets import load_dataset
import transformers  # noqa: F401  (fail early if transformers is missing)

print("--- AUTHENTICATION ---")
login(add_to_git_credential=False)

MODELS = [
    "meta-llama/Meta-Llama-3-8B",
    "google/gemma-7b",
    "mistralai/Mistral-7B-v0.1"
]

print("\n--- DOWNLOADING MODELS ---")
for model_id in MODELS:
    print(f"Downloading {model_id}...")
    snapshot_download(repo_id=model_id)
    print(f"{model_id} cached.")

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
print("Data saved to ./data/ folder.")

print("\nAll downloads complete. You are ready to submit the SLURM job.")