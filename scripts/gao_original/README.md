# Running Gao et al. (2025)'s released code unmodified

Used to verify our reimplementation (`scripts/reproduce_xmrc.py`); results in `metrics/gao_original_code.json`
via `analysis/gao_original_code.py`.

1. `git clone https://github.com/NJUNLP/Cross-Lingual-Context-Retrieval.git repo` into a run directory
   (we used commit recorded in `metrics/gao_original_code.json`).
2. In `repo/models/`, symlink each key of their `assets/model_paths.json` used here (`llama-3.1-base-8b`,
   `llama-3.1-base-70b`, `llama-3.1-instruct-70b`, `qwen-2.5-instruct-72b`) to the Hugging Face snapshot.
3. Submit `run_gao.sh` with `M` (their model key), `S` (size) and `V` (v1|v2) in the environment, e.g.
   `M=llama-3.1-base S=8b V=v1 sbatch --gres=gpu:1 --export=ALL run_gao.sh` (4 GPUs for 70B/72B).
   vLLM workers must use `fork`: their script has no `__main__` guard, so `spawn` fails at start-up.
4. vLLM does not exit after the last language; `reap.sh` cancels each job once all 12 logs are complete.
5. `.venv/bin/python analysis/gao_original_code.py <run directory>` scores the logs with their own
   `eval_xquad.py` and `xquad_lang_detect.py` and compares them with ours.

Paths in the scripts point at our cluster's scratch space; adjust them for another machine.
