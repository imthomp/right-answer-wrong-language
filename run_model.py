import os
import sys
import argparse
import json
import torch
import random
import re
import string
import pandas as pd
from collections import Counter
from tqdm import tqdm
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# --- Configuration ---
parser = argparse.ArgumentParser()
parser.add_argument("--model_id", type=str, required=True)
parser.add_argument("--epochs", type=int, default=3)
args = parser.parse_args()

MODEL_ID = args.model_id
os.environ.pop("CUDA_VISIBLE_DEVICES", None)

# --- Haystack Logic (The Upgrade) ---
def generate_haystack(correct_context, distractors, total_tokens, depth_percent, tokenizer):
    """
    Hides the 'correct_context' inside 'distractors' at a specific depth.
    """
    # 1. Tokenize the needle (correct context)
    needle_ids = tokenizer(correct_context, add_special_tokens=False)["input_ids"]
    
    # 2. Calculate remaining space for noise
    noise_budget = total_tokens - len(needle_ids)
    if noise_budget < 0: noise_budget = 0
    
    # 3. Build Noise (Distractors)
    current_noise_ids = []
    while len(current_noise_ids) < noise_budget:
        # Pick a random distractor paragraph
        d = random.choice(distractors)
        d_ids = tokenizer(d, add_special_tokens=False)["input_ids"]
        current_noise_ids.extend(d_ids)
    
    # Trim to exact budget
    current_noise_ids = current_noise_ids[:noise_budget]
    
    # 4. Insert Needle at Depth
    # Depth 0% = Start, 100% = End
    insert_idx = int(len(current_noise_ids) * (depth_percent / 100))
    
    final_ids = (
        current_noise_ids[:insert_idx] + 
        needle_ids + 
        current_noise_ids[insert_idx:]
    )
    
    return tokenizer.decode(final_ids)

# --- Standard Metric Helpers ---
def normalize_answer(s):
    def remove_articles(text): return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text): return ' '.join(text.split())
    def remove_punc(text): return ''.join(ch for ch in text if ch not in set(string.punctuation))
    return white_space_fix(remove_articles(remove_punc(s.lower())))

def f1_score(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall) * 100

def get_model_response(model, tokenizer, context, query):
    prompt = f"Context: {context}\n\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192).to("cuda")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    new_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).split("\n")[0].strip()

# --- Evaluation Loops ---
def run_heatmap_eval(model, tokenizer, dataset, train_dataset):
    # Configurations for the Heatmap
    # We test 3 lengths and 3 depths
    lengths = [2000, 4000, 8000] # Tokens
    depths = [0, 50, 100]        # Percent
    
    # We need a pool of text to use as noise. We use the training set for this.
    distractor_pool = train_dataset["context"]
    
    results_matrix = [] # Stores (Length, Depth, Score)
    
    print("\n--- Starting Heatmap Evaluation ---")
    
    # Use a smaller subset for heatmap to save time (e.g., 50 examples per configuration)
    eval_subset = dataset.select(range(min(50, len(dataset))))

    for length in lengths:
        for depth in depths:
            print(f"Testing: Length={length}, Depth={depth}%")
            scores = []
            
            for ex in tqdm(eval_subset, leave=False):
                # Dynamic Haystack Generation
                haystack = generate_haystack(
                    correct_context=ex["context"], 
                    distractors=distractor_pool, 
                    total_tokens=length, 
                    depth_percent=depth, 
                    tokenizer=tokenizer
                )
                
                pred = get_model_response(model, tokenizer, haystack, ex["question"])
                
                # We take max F1 over valid answers
                f1 = max([f1_score(pred, ans) for ans in ex["answers"]["text"]])
                scores.append(f1)
            
            avg_score = sum(scores) / len(scores)
            results_matrix.append({
                "Context Length": length,
                "Depth (%)": depth,
                "F1 Score": avg_score
            })
            
    return results_matrix

# --- Main Execution ---
print(f"--- Processing {MODEL_ID} ---")
torch.manual_seed(42); random.seed(42)

# Load Data
train_data = load_from_disk("./data/train")
test_data = load_from_disk("./data/test")

# Load Model
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto", trust_remote_code=True)

# 1. Baseline Heatmap
print("Running Baseline Heatmap...")
base_model.eval()
baseline_heatmap = run_heatmap_eval(base_model, tokenizer, test_data, train_data)

# 2. Fine-Tuning
print("Fine-Tuning...")
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
base_model = prepare_model_for_kbit_training(base_model)
peft_model = get_peft_model(base_model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))

def fmt(ex): return {"text": f"Context: {ex['context']}\n\nQuestion: {ex['question']}\nAnswer: {ex['answers']['text'][0]}"}
trainer = SFTTrainer(model=peft_model, train_dataset=train_data.map(fmt), args=TrainingArguments(output_dir="tmp", num_train_epochs=args.epochs, per_device_train_batch_size=2, logging_steps=10), dataset_text_field="text", max_seq_length=2048)
trainer.train()

# 3. Tuned Heatmap
print("Running Tuned Heatmap...")
tuned_model = trainer.model
tuned_model.eval()
tuned_heatmap = run_heatmap_eval(tuned_model, tokenizer, test_data, train_data)

# Save Results
final_data = {
    "model_id": MODEL_ID,
    "baseline_heatmap": baseline_heatmap,
    "tuned_heatmap": tuned_heatmap
}

safe_name = MODEL_ID.split('/')[-1]
with open(f"./metrics/{safe_name}_heatmap.json", "w") as f:
    json.dump(final_data, f, indent=4)

print("Done.")