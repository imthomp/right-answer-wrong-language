# Needle in a Haystack

Evaluates how well large language models retrieve specific information from long multilingual contexts — the classic "needle in a haystack" setup applied cross-lingually.

Tests whether models can locate a planted fact in a long distractor document when the needle and haystack are in different languages, probing for cross-lingual retrieval degradation as context length and language distance increase.

## Setup

```bash
uv venv && source .venv/bin/activate
uv sync
```

## Usage

```bash
python run_model.py      # Run retrieval experiments
python plot_heatmap.py   # Generate performance heatmaps
```

A FastAPI server (`app.py`) is also provided for interactive querying.

## Project Structure

```
data/           # Needle/haystack corpora by language
models/         # Downloaded model weights
metrics/        # Evaluation metric implementations
logs/           # Experiment logs
```
