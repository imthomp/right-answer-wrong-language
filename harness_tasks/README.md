# Script-aware companion tasks for lm-evaluation-harness

These tasks fix one scoring problem in cross-lingual QA with generative models. When the question and the
reference answer are in different languages, a correct answer in the question's language scores zero.

## `mlqa_sa/`: MLQA, both directions

The stock `mlqa_X_en` tasks pose an English question about an X-language passage and score the answer
against the X-language span. The `mlqa_en_X` tasks pose an X-language question about an English passage
and score against the English span. In both cases, a model that answers correctly in the other language
gets F1 = 0.

The companion tasks `mlqa_sa_X_en` (tag `mlqa_sa`) and `mlqa_sa_en_X` (tag `mlqa_sa_rev`) keep the
stock prompt, generation settings and native `f1` / `exact_match`. They also report:

| metric | meaning |
|---|---|
| `f1_sa`, `exact_match_sa` | best of the native score and the score against MLQA's parallel answer in the other language, matched by MLQA's shared question ids |
| `english_output` | share of answers written in English (letters over 80% ASCII). Only meaningful for non-Latin contexts. |

Because both scores come from the same generation, `f1_sa - f1` is a paired measure of how much credit
the stock metric withholds. Over 300 items, the companion tasks reproduce the stock tasks' generations
and native scores exactly.

```bash
# lm-evaluation-harness 0.4.13; facebook/mlqa uses a loading script, so datasets<4 is required
pip install "lm-eval[hf]==0.4.13" "datasets==3.6.0"
export HF_DATASETS_TRUST_REMOTE_CODE=1
lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16 \
  --tasks mlqa_sa,mlqa_sa_rev --include_path harness_tasks/mlqa_sa --batch_size auto --log_samples \
  --output_path results/
```

## `xor_rc/`: XOR-TyDi reading comprehension

This task poses a native-language question (ar, bn, fi, ja, ko, ru, te) about an English Wikipedia
passage and scores the answer against the English span (`coastalcph/tydi_xor_rc`, answerable validation
items). Few items have an in-language reference, so the script-aware score comes from translating the
logged predictions to English afterwards.

## Caveats

- SA F1 can only add credit, because it takes the better of two references. To isolate the credit for
  answers in the other language, compare SA - stock for answers in that language with answers in the
  context language.
- SA F1 still misses some correct answers in the other language: paraphrases, verbose chat answers and
  normalization differences such as "dirt-road" vs. "dirt roads". The gain it reports is therefore
  conservative.

## `afriqa_sa/`: AfriQA (nine African languages)

The stock `afriqa_<lang>_prompt_1` tasks (afrobench) pose a question in an African language about a gold passage in
English (French for Fon) and score the answer against the passage-language span only. The companion tasks
`afriqa_sa_<lang>` (tag `afriqa_sa`) keep the stock prompt, generation and filters (zero-shot; the stock Swahili task
fails to build because it asks for a train split that Swahili lacks) and add `f1_sa` / `exact_match_sa` against
AfriQA's annotated answer in the question's language, `contains`, `f1_lang`, `refs_differ` and `lang_output` (the
answer matches the question-language reference better; all nine languages are in Latin script, so an ASCII test
cannot tell). Checked against the stock tasks on Llama-3.1-8B (eight languages): identical prompts and generation
arguments on every item, and the companion's `f1` reproduces the stock F1 exactly on the same answers. Two runs on
different GPUs (H100, A100) gave identical answers on 94-97% of items per language; vLLM greedy decoding is not
hardware-invariant. In a five-model pilot, models answered in the question's language on at most 9% of items and the
gain was below 1 F1: with an English prompt and passage, this task shows little answer-language artifact.
