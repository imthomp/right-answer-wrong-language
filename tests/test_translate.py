"""Regression test: translate_batch must tag the source language for NLLB (it used to leave eng_Latn)."""
import sys
import types
from contextlib import nullcontext

import pytest


@pytest.fixture
def translate_mod(monkeypatch):
    # stub torch/transformers so the test runs without the heavy dependencies
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False),
                                  no_grad=nullcontext, float16="float16")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoTokenizer=None, AutoModelForSeq2SeqLM=None))
    monkeypatch.delitem(sys.modules, "translate", raising=False)
    from raww import translate
    return translate


class FakeTokenizer:
    def __init__(self):
        self.src_lang = "eng_Latn"
        self.seen_src = []

    def __call__(self, chunk, **kw):
        self.seen_src.append(self.src_lang)
        return {"input_ids": chunk}

    def convert_tokens_to_ids(self, tok):
        return tok

    def batch_decode(self, tokens, **kw):
        return tokens


class FakeModel:
    def generate(self, input_ids, forced_bos_token_id, max_length):
        return [f"{forced_bos_token_id}:{t}" for t in input_ids]


@pytest.mark.parametrize("src,code", [("ar", "ara_Arab"), ("zh", "zho_Hans"), ("hin_Deva", "hin_Deva")])
def test_translate_batch_sets_source_language(translate_mod, monkeypatch, src, code):
    tok = FakeTokenizer()
    monkeypatch.setattr(translate_mod, "_tokenizer", tok)
    monkeypatch.setattr(translate_mod, "_model", FakeModel())
    out = translate_mod.translate_batch(["a", "b", "c"], src, "en", batch_size=2)
    assert tok.seen_src == [code, code]
    assert out == ["eng_Latn:a", "eng_Latn:b", "eng_Latn:c"]
