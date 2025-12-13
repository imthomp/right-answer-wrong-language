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

# --- Haystack Logic ---
def generate_haystack(correct_context, distractors, total_tokens, depth_percent, tokenizer):
    needle_ids = tokenizer(correct_context, add_special_tokens=False)["input_ids"]
    noise_budget = total_tokens - len(needle_ids)
    if noise_budget < 0: noise_budget = 0
    
    current_noise_ids = []
    while len(current_noise_ids) < noise_budget:
        d = random.choice(distractors)
        d_ids = tokenizer(d, add_special_tokens=False)["input_ids"]
        current_noise_ids.extend(d_ids)
    
    current_noise_ids = current_noise_ids[:noise_budget]
    insert_idx = int(len(current_noise_ids) * (depth_percent / 100))
    final_ids = current_noise_ids[:insert_idx] + needle_ids + current_noise_ids[insert_idx:]
    return tokenizer.decode(final_ids)

# --- Metric Helpers ---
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
    lengths = [2000, 4000, 8000]
    depths = [0, 50, 100]
    distractor_pool = train_dataset["context"]
    results_matrix = []
    
    print("\n--- Starting Heatmap Evaluation ---")
    eval_subset = dataset.select(range(min(50, len(dataset))))

    for length in lengths:
        for depth in depths:
            print(f"Testing: Length={length}, Depth={depth}%")
            scores = []
            for ex in tqdm(eval_subset, leave=False):
                haystack = generate_haystack(ex["context"], distractor_pool, length, depth, tokenizer)
                pred = get_model_response(model, tokenizer, haystack, ex["question"])
                f1 = max([f1_score(pred, ans) for ans in ex["answers"]["text"]])
                scores.append(f1)
            results_matrix.append({"Context Length": length, "Depth (%)": depth, "F1 Score": sum(scores)/len(scores)})
    return results_matrix

# --- Main Execution ---
print(f"--- Processing {MODEL_ID} ---")
torch.manual_seed(42); random.seed(42)

# Load Data
train_data = load_from_disk("./data/train")
test_data = load_from_disk("./data/test")

# Load Model
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, 
    trust_remote_code=True, 
    local_files_only=True,    # Force offline
    fix_mistral_regex=False   # Skip the internet check for Mistral
)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# FIX: Set max length here. The trainer will respect this property.
tokenizer.model_max_length = 2048

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, 
    quantization_config=bnb_config, 
    device_map="auto", 
    trust_remote_code=True, 
    local_files_only=True  # Force offline
)

# 1. Baseline Heatmap
print("Running Baseline Heatmap...")
base_model.eval()
baseline_heatmap = run_heatmap_eval(base_model, tokenizer, test_data, train_data)

# 2. Fine-Tuning
print("Fine-Tuning...")
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
base_model = prepare_model_for_kbit_training(base_model)
peft_model = get_peft_model(base_model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))

# --- MANUAL FORMATTING (Matches your Reference File) ---
def format_prompt_manual(example):
    # Handle SQuAD structure
    ans_text = example['answers']['text'][0] if len(example['answers']['text']) > 0 else ""
    text = f"Context: {example['context']}\n\nQuestion: {example['question']}\nAnswer: {ans_text}"
    text += tokenizer.eos_token
    return {"text": text}

print("Manually formatting training data...")
formatted_train_data = train_data.map(format_prompt_manual, remove_columns=train_data.column_names)

# --- TRAINER SETUP ---
# EXACT match to your "Old Way" reference:
# 1. No 'dataset_text_field' arg
# 2. No 'max_seq_length' arg (relies on tokenizer.model_max_length set above)
# 3. Standard TrainingArguments

training_args = TrainingArguments(
    output_dir="tmp",
    num_train_epochs=args.epochs,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    optim="adamw_torch",
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False
)

trainer = SFTTrainer(
    model=peft_model,
    train_dataset=formatted_train_data,
    args=training_args
)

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

print("Saving model...")
trainer.save_model(f"./models/{safe_name}_finetuned")

print("Done.")