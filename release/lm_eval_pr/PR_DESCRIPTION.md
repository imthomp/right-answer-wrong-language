## Add `mlqa_sa`: MLQA with script-aware and content-based scoring

This PR adds companion tasks to the existing `mlqa` tasks. They report extra scores for generative models
in MLQA's cross-lingual configurations. Prompts, generation settings, data and native metrics are
unchanged.

**Problem.** In `mlqa_X_en` and `mlqa_en_X`, the question and passage are in different languages. The
answer is scored only against the passage-language span, so a correct answer written in the question's
language gets F1 = 0. English-tuned and instruction-tuned models often answer this way. For example,
they answer an English question about an Arabic passage in English.

**What the tasks add** (same generation as the stock task):
- `f1_sa` / `exact_match_sa`: the better of the native score and the score against MLQA's parallel answer
  in the question's language, matched by MLQA's shared question ids.
- `contains`: 1 if a normalized reference in either language occurs in the answer. This credits correct
  answers given as long sentences or without the expected format.
- `english_output`: share of answers written in English, for non-Latin passages.

**Effect.** On 33 open models (1B–14B, base and instruction-tuned), `f1_sa` exceeds `f1` by about 15
points on average on `mlqa_{ar,zh,hi}_en`. The model ranking also changes (Kendall's tau 0.73, against
0.98 or more from resampling items alone). An analysis is forthcoming.

**Checks.**
- On 300 items, generations and native `f1` / `exact_match` are identical to the stock tasks (vLLM
  backend).
- `contains` agrees with an independent implementation on 815,670 logged predictions.

**Notes.**
- `facebook/mlqa` is loaded by a dataset script, like the stock tasks.
- The tasks are tagged `mlqa_sa` (X->en) and `mlqa_sa_rev` (en->X); nothing in the existing `mlqa` tasks changes.
