"""Translation utility using NLLB-200-distilled-600M (offline-safe).

Provides translate_text() for single strings and translate_batch() for lists.
Used by scripts/evaluate.py for the translate_then_extract and extract_then_translate pipelines.

NLLB language codes for our target languages:
  en -> eng_Latn, ar -> ara_Arab, zh -> zho_Hans,
  hi -> hin_Deva, th -> tha_Thai, de -> deu_Latn,
  es -> spa_Latn, ru -> rus_Cyrl
"""

import pathlib
import os

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

LANG_CODE = {
    "en": "eng_Latn",
    "ar": "ara_Arab",
    "zh": "zho_Hans",
    "hi": "hin_Deva",
    "th": "tha_Thai",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "ru": "rus_Cyrl",
    "vi": "vie_Latn",
}

_MODEL_ID = "facebook/nllb-200-distilled-600M"
_model = None
_tokenizer = None


def _load():
    global _model, _tokenizer
    if _model is not None:
        return
    hub = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"
    snaps = sorted((hub / ("models--" + _MODEL_ID.replace("/", "--")) / "snapshots").iterdir())
    local = str(snaps[-1])
    _tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    _model = AutoModelForSeq2SeqLM.from_pretrained(
        local, local_files_only=True, torch_dtype=torch.float16,
    )
    _model.eval()
    if torch.cuda.is_available():
        _model = _model.cuda()


def translate_text(text, src_lang, tgt_lang="eng_Latn", max_length=512):
    """Translate a single string. src_lang/tgt_lang are NLLB codes or our 2-letter codes."""
    src = LANG_CODE.get(src_lang, src_lang)
    tgt = LANG_CODE.get(tgt_lang, tgt_lang)
    results = translate_batch([text], src, tgt, max_length=max_length)
    return results[0]


def translate_batch(texts, src_lang, tgt_lang="eng_Latn", max_length=512, batch_size=16):
    """Translate a list of strings. src_lang/tgt_lang are NLLB codes or our 2-letter codes."""
    src = LANG_CODE.get(src_lang, src_lang)
    tgt = LANG_CODE.get(tgt_lang, tgt_lang)
    _load()
    # NLLB tags the input with the tokenizer's src_lang (default eng_Latn); without this every source was
    # encoded as English. Fixed 2026-12-04; outputs translated before then used the English tag.
    _tokenizer.src_lang = src
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        inputs = _tokenizer(
            chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        )
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        forced_bos = _tokenizer.convert_tokens_to_ids(tgt)
        with torch.no_grad():
            tokens = _model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_length=max_length,
            )
        decoded = _tokenizer.batch_decode(tokens, skip_special_tokens=True)
        out.extend(decoded)
    return out
