# MLQA, script-aware scoring (`mlqa_sa`)

### Paper

MLQA: Evaluating Cross-lingual Extractive Question Answering (Lewis et al., ACL 2020).
https://arxiv.org/abs/1910.07475

These tasks are companions to the existing `mlqa` tasks. They keep the stock prompt, generation settings
and native `f1` / `exact_match`, and add scores for one problem that affects generative models.

In the cross-lingual configurations, the question and the passage are in different languages. The
stock metric scores the answer against the passage-language span only. A model that finds the right
answer but writes it in the question's language therefore gets F1 = 0. For example, it might answer
"Denver Broncos" to an English question about an Arabic passage whose span is "البرونكوس". This happens
often with English-tuned and instruction-tuned models, and it can reorder model rankings.

The tasks add three metrics, all computed from the same generation:

| metric | meaning |
|---|---|
| `f1_sa`, `exact_match_sa` | best of the native score and the score against MLQA's parallel answer in the question's language, matched by MLQA's shared question ids |
| `contains` | 1 if a normalized reference in either language occurs in the answer, whatever its length or format. It is lenient to answers that name several candidates; report it next to F1, not instead of it. |
| `english_output` | share of answers written in English (letters over 80% ASCII); only meaningful for non-Latin-script passages |

`f1_sa - f1` is a paired measure of the credit the stock metric withholds for answers in the other
language. `contains` additionally credits correct answers given in long or unformatted form.

### Citation

```
@inproceedings{lewis-etal-2020-mlqa,
    title = "{MLQA}: Evaluating Cross-lingual Extractive Question Answering",
    author = "Lewis, Patrick and Oguz, Barlas and Rinott, Ruty and Riedel, Sebastian and Schwenk, Holger",
    booktitle = "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics",
    year = "2020",
    pages = "7315--7330",
}
```

### Groups, Tags, and Tasks

#### Tags

* `mlqa_sa`: X-language passage, English question (`mlqa_sa_{ar,de,es,hi,vi,zh}_en`)
* `mlqa_sa_rev`: English passage, X-language question (`mlqa_sa_en_{ar,de,es,hi,vi,zh}`)

#### Tasks

* `mlqa_sa_{ar,de,es,hi,vi,zh}_en`: same data, prompt and native metric as `mlqa_{ar,de,es,hi,vi,zh}_en`
* `mlqa_sa_en_{ar,de,es,hi,vi,zh}`: same data, prompt and native metric as `mlqa_en_{ar,de,es,hi,vi,zh}`

The parallel answer comes from the same-language split of the other language (`mlqa.en.en` for X->en
tasks, `mlqa.X.X` for en->X tasks).

### Checklist

For adding novel benchmarks/datasets to the library:
* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
    The native `f1` / `exact_match` reuse `lm_eval/tasks/mlqa/utils.py`. On 300 items, generations
    and native scores match the stock `mlqa` tasks exactly.

If other tasks on this dataset are already supported:
* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant?
