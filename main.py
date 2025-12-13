import os
import subprocess
import json

# --- Configuration ---
MODELS_TO_RUN = [
    "meta-llama/Meta-Llama-3-8B",
    "google/gemma-7b",
    "mistralai/Mistral-7B-v0.1"
]
TRAIN_EPOCHS = 3

# --- Experiment Loop ---
def run_experiments():
    # We no longer check for HF_TOKEN because we are offline
    
    os.makedirs("metrics", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Check if data exists
    if not os.path.exists("./data/train"):
        print("ERROR: Data not found! Did you run setup.py on the login node?")
        return

    for model in MODELS_TO_RUN:
        print(f"\n>>> LAUNCHING JOB FOR: {model} <<<")
        model_name = model.split('/')[-1]
        
        cmd = [
            "python", "run_model.py",
            "--model_id", model,
            "--epochs", str(TRAIN_EPOCHS)
        ]
        
        with open(f"logs/{model_name}.log", "w") as logfile:
            # Pass environment variables so the subprocess knows we are offline
            process = subprocess.run(cmd, stdout=logfile, stderr=subprocess.STDOUT, env=os.environ.copy())
            
        if process.returncode == 0:
            print(f"SUCCESS: {model}")
        else:
            print(f"FAILURE: {model} (Check logs/{model_name}.log)")

# --- Report Generation ---
def generate_report():
    print("\n" + "="*80)
    print(f"{'FINAL RESULTS SUMMARY':^80}")
    print("="*80)
    print(f"{'Model':<30} | {'F1':<8} | {'EM':<8} | {'Base F1':<8} | {'Delta':<8}")
    print("-" * 80)
    
    for model in MODELS_TO_RUN:
        safe_name = model.split('/')[-1]
        fname = f"./metrics/{safe_name}_results.json"
        
        if os.path.exists(fname):
            with open(fname, 'r') as f:
                res = json.load(f)
            
            tuned_f1 = res['tuned_f1']
            tuned_em = res['tuned_em']
            base_f1 = res['baseline_f1']
            delta = tuned_f1 - base_f1
            
            print(f"{safe_name:<30} | {tuned_f1:<8.1f} | {tuned_em:<8.1f} | {base_f1:<8.1f} | {delta:<+8.1f}")
        else:
            print(f"{safe_name:<30} | {'FAIL':<8} | {'FAIL':<8} | {'FAIL':<8} | {'-'}")

if __name__ == "__main__":
    run_experiments()
    generate_report()