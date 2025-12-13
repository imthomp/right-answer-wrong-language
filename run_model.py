import os
import sys
import argparse
import json
import torch
import numpy as np
import random
import re
import string
from collections import Counter
from tqdm import tqdm
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# --- Argument Parsing ---
parser = argparse.ArgumentParser()
parser.add_argument("--model_id", type=str, required=True)
parser.add_argument("--epochs", type=int, default=3)
args = parser.parse_args()

MODEL_ID = args.model_id
os.environ.pop("CUDA_VISIBLE_DEVICES", None) # Let SLURM handle this

# --- Metric Helper Functions (SQuAD Standard) ---
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall) * 100

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth)) * 100

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    """SQuAD has multiple valid answers; we take the best score."""
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)

def get_model_response(model, tokenizer, context, query):
    # Prompt format: Instruct format usually works best, but we keep it simple for base models
    prompt = f"Context: {context}\n\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True).to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50, # Answers are usually short
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )
    try:
        input_length = inputs["input_ids"].shape[1]
        new_tokens = outputs[0, input_length:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Cut off if the model starts generating a new question
        return answer.split("\n")[0].strip()
    except:
        return ""

def evaluate_model(model, tokenizer, dataset):
    f1_scores = []
    em_scores = []
    
    for example in tqdm(dataset, desc="Eval"):
        context = example['context']
        question = example['question']
        ground_truths = example['answers']['text'] # List of valid answers
        
        prediction = get_model_response(model, tokenizer, context, question)
        
        em = metric_max_over_ground_truths(exact_match_score, prediction, ground_truths)
        f1 = metric_max_over_ground_truths(f1_score, prediction, ground_truths)
        
        em_scores.append(em)
        f1_scores.append(f1)
            
    avg_em = sum(em_scores) / len(em_scores)
    avg_f1 = sum(f1_scores) / len(f1_scores)
    return avg_f1, avg_em

# --- Main Execution ---
print(f"--- Processing {MODEL_ID} ---")
torch.manual_seed(42)

# 1. Load Data
try:
    train_dataset = load_from_disk("./data/train")
    test_dataset = load_from_disk("./data/test")
except:
    sys.exit("Data not found.")

# 2. Load Model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", 
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
)
base_model.config.pad_token_id = tokenizer.pad_token_id

# 3. Baseline Eval
print("Running Baseline Eval...")
base_model.eval()
base_f1, base_em = evaluate_model(base_model, tokenizer, test_dataset)
print(f"Baseline F1: {base_f1:.2f} | EM: {base_em:.2f}")

# 4. Fine-Tuning
print("Preparing LoRA...")
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
base_model = prepare_model_for_kbit_training(base_model)

# Target modules for Llama 3 / Gemma / Mistral
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=target_modules
)
peft_model = get_peft_model(base_model, lora_config)

def fmt_train(ex):
    # Training prompt: "Context: ... Question: ... Answer: ..."
    # We take the first answer for training (SQuAD training set usually has 1)
    ans = ex['answers']['text'][0]
    return {"text": f"Context: {ex['context']}\n\nQuestion: {ex['question']}\nAnswer: {ans}"}

formatted_train = train_dataset.map(fmt_train)

training_args = TrainingArguments(
    output_dir=f"./models/checkpoints/{MODEL_ID.split('/')[-1]}",
    per_device_train_batch_size=2, # Increased batch size slightly
    gradient_accumulation_steps=4,
    num_train_epochs=args.epochs,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="no",
    report_to="none",
    fp16=True
)

trainer = SFTTrainer(
    model=peft_model,
    train_dataset=formatted_train,
    args=training_args,
    dataset_text_field="text",
    max_seq_length=2048
)

print(f"Training for {args.epochs} epochs...")
trainer.train()

# 5. Final Eval
print("Running Final Eval...")
tuned_model = trainer.model
tuned_model.eval()
tuned_f1, tuned_em = evaluate_model(tuned_model, tokenizer, test_dataset)

# 6. Save
results = {
    "model_id": MODEL_ID,
    "baseline_f1": base_f1,
    "baseline_em": base_em,
    "tuned_f1": tuned_f1,
    "tuned_em": tuned_em
}

with open(f"./metrics/{MODEL_ID.split('/')[-1]}_results.json", "w") as f:
    json.dump(results, f, indent=4)