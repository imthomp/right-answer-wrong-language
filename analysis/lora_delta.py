"""LoRA weight-delta analysis (RQ4a) — zero new compute, CPU only.

For each fine-tuned adapter, the effective weight update is  ΔW = (alpha/r) * B @ A.
Reports both absolute Frobenius norms and *relative* norms ‖ΔW‖ / ‖W_base‖, which
remove the GQA dimensionality confound (Llama/Mistral k/v output dims are 1/4 of q/o
due to 8 KV heads vs 32 query heads; raw norms over-count q/o for those models).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import re
import json

import torch
from safetensors import safe_open

sys_path_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.path.insert(0, sys_path_dir)
from raww.qa_utils import _resolve_local

ADAPTERS = {
    "Llama-3.1-8B":    ("models/llama3.1_finetuned",          "meta-llama/Llama-3.1-8B"),
    "Gemma-7B":         ("models/gemma-7b_finetuned",           "google/gemma-7b"),
    "Mistral-7B-v0.1":  ("models/Mistral-7B-v0.1_finetuned",   "mistralai/Mistral-7B-v0.1"),
}

RETRIEVAL = {"q_proj", "k_proj"}
CONTENT   = {"v_proj", "o_proj"}

ADAPTER_RE = re.compile(
    r"layers\.(\d+)\..*\.(q_proj|k_proj|v_proj|o_proj)\.lora_([AB])\.weight"
)
BASE_RE = re.compile(
    r"model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight"
)


def load_adapter_deltas(adapter_path):
    """Return {(layer, module): ΔW tensor} using scale = alpha/r."""
    cfg   = json.load(open(os.path.join(adapter_path, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    pairs = {}
    with safe_open(os.path.join(adapter_path, "adapter_model.safetensors"),
                   framework="pt") as f:
        for k in f.keys():
            m = ADAPTER_RE.search(k)
            if not m:
                continue
            layer, module, ab = int(m.group(1)), m.group(2), m.group(3)
            pairs.setdefault((layer, module), {})[ab] = f.get_tensor(k)
    return {key: scale * (ab["B"].float() @ ab["A"].float())
            for key, ab in pairs.items()}


def load_base_norms(model_id):
    """Return {(layer, module): ‖W_base‖_F} by reading only the relevant shards."""
    local = _resolve_local(model_id)
    index_path = os.path.join(local, "model.safetensors.index.json")
    if os.path.exists(index_path):
        weight_map = json.load(open(index_path))["weight_map"]
        # collect only the shards that contain our projection weights
        needed = {}  # shard_file -> [keys]
        for k, shard in weight_map.items():
            if BASE_RE.search(k):
                needed.setdefault(shard, []).append(k)
    else:
        # single shard
        st = os.path.join(local, "model.safetensors")
        with safe_open(st, framework="pt") as f:
            needed = {"model.safetensors": [k for k in f.keys() if BASE_RE.search(k)]}

    norms = {}
    for shard, keys in needed.items():
        shard_path = os.path.join(local, shard)
        with safe_open(shard_path, framework="pt") as f:
            for k in keys:
                m = BASE_RE.search(k)
                if not m:
                    continue
                layer, module = int(m.group(1)), m.group(2)
                W = f.get_tensor(k).float()
                norms[(layer, module)] = torch.linalg.norm(W).item()
    return norms


def summarize(delta_norms, base_norms):
    abs_by_mod, rel_by_mod = {}, {}
    retr_abs, cont_abs = 0.0, 0.0
    retr_rel, cont_rel = 0.0, 0.0

    for (layer, module), dW in delta_norms.items():
        a = torch.linalg.norm(dW).item()
        b = base_norms.get((layer, module), float("nan"))
        r = a / b if b and b == b else float("nan")

        abs_by_mod[module] = abs_by_mod.get(module, 0.0) + a
        rel_by_mod[module] = rel_by_mod.get(module, 0.0) + r

        if module in RETRIEVAL:
            retr_abs += a; retr_rel += r
        elif module in CONTENT:
            cont_abs += a; cont_rel += r

    tot_abs = retr_abs + cont_abs
    tot_rel = retr_rel + cont_rel
    return {
        "abs_by_module": abs_by_mod,
        "rel_by_module": rel_by_mod,
        "retrieval_share_abs": retr_abs / tot_abs if tot_abs else float("nan"),
        "retrieval_share_rel": retr_rel / tot_rel if tot_rel else float("nan"),
    }


def main():
    report = {}
    print(f"{'model':<18}  {'q_abs':>7} {'k_abs':>7} {'v_abs':>7} {'o_abs':>7}"
          f"  {'q_rel':>7} {'k_rel':>7} {'v_rel':>7} {'o_rel':>7}"
          f"  {'qk/abs':>7} {'qk/rel':>7}")
    print("-" * 100)

    for name, (adapter_path, model_id) in ADAPTERS.items():
        print(f"  loading base norms for {name} ...", flush=True)
        deltas    = load_adapter_deltas(adapter_path)
        base_norms = load_base_norms(model_id)
        s = summarize(deltas, base_norms)

        ab = s["abs_by_module"]
        rb = s["rel_by_module"]
        report[name] = {
            "abs_by_module": ab,
            "rel_by_module": rb,
            "retrieval_share_abs": s["retrieval_share_abs"],
            "retrieval_share_rel": s["retrieval_share_rel"],
        }
        print(f"{name:<18}"
              f"  {ab.get('q_proj',0):7.2f} {ab.get('k_proj',0):7.2f}"
              f" {ab.get('v_proj',0):7.2f} {ab.get('o_proj',0):7.2f}"
              f"  {rb.get('q_proj',0):7.4f} {rb.get('k_proj',0):7.4f}"
              f" {rb.get('v_proj',0):7.4f} {rb.get('o_proj',0):7.4f}"
              f"  {s['retrieval_share_abs']:7.3f} {s['retrieval_share_rel']:7.3f}")

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/lora_delta.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved -> metrics/lora_delta.json")


if __name__ == "__main__":
    main()
