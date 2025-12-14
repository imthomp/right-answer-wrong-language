import json
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os

result_files = glob.glob("./metrics/*_heatmap.json")

if not result_files:
    print("No result files found in ./metrics/")
    exit()

for file_path in result_files:
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    model_name = data["model_id"]
    
    df_base = pd.DataFrame(data["baseline_heatmap"])
    pivot_base = df_base.pivot(index="Depth (%)", columns="Context Length", values="F1 Score")
    
    df_tuned = pd.DataFrame(data["tuned_heatmap"])
    pivot_tuned = df_tuned.pivot(index="Depth (%)", columns="Context Length", values="F1 Score")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(pivot_base, annot=True, cmap="RdYlGn", vmin=0, vmax=100, ax=axes[0], fmt=".1f")
    axes[0].set_title(f"Baseline: {model_name}\n(F1 Score)")
    
    sns.heatmap(pivot_tuned, annot=True, cmap="RdYlGn", vmin=0, vmax=100, ax=axes[1], fmt=".1f")
    axes[1].set_title(f"Fine-Tuned: {model_name}\n(F1 Score)")
    
    plt.tight_layout()
    
    safe_name = model_name.split('/')[-1]
    save_path = f"./metrics/{safe_name}_heatmap.png"
    plt.savefig(save_path)
    print(f"Saved heatmap to {save_path}")