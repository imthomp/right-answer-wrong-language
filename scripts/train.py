"""LoRA fine-tuning on English SQuAD (lifted verbatim from scripts/run_model.py).

Kept separate from evaluation so adapters can be re-evaluated cross-lingually without
retraining. The core cross-lingual study (RQ2) tests *transfer* of these adapters and
does not require running this script — the three adapters already exist under
models/*_finetuned/.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # raww package  # noqa: E401,E702

import os
import argparse

import torch
from datasets import load_from_disk, concatenate_datasets
from transformers import TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

from raww.qa_utils import load_model_and_tokenizer


def format_prompt_manual(example, tokenizer):
    ans_text = example["answers"]["text"][0] if len(example["answers"]["text"]) > 0 else ""
    text = f"Context: {example['context']}\n\nQuestion: {example['question']}\nAnswer: {ans_text}"
    text += tokenizer.eos_token
    return {"text": text}


NEEDLE_POOL = 200   # scripts/evaluate.py samples needles from the first 200 XQuAD items


def load_train_data(data_langs):
    """Load training data. 'en' uses SQuAD train split; 'xquad_en' uses matched XQuAD en split; others use XQuAD validation splits."""
    splits = []
    for lang in data_langs:
        if lang == "en":
            splits.append(load_from_disk("./data/train"))
        elif lang == "xquad_en":
            splits.append(load_from_disk("./data/xquad/en"))
        else:
            splits.append(load_from_disk(f"./data/xquad/{lang}"))
    return concatenate_datasets(splits) if len(splits) > 1 else splits[0]


def main(args):
    torch.manual_seed(args.seed)
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    model, tokenizer = load_model_and_tokenizer(args.model_id)
    train_data = load_train_data(args.data_langs)
    if args.exclude_needle_pool:
        # hold out the NIAH needle content: drop every item whose paragraph is one of the paragraphs
        # of the first NEEDLE_POOL items (XQuAD splits are index-aligned across languages)
        needle_ctx = set(train_data["context"][:NEEDLE_POOL])
        train_data = train_data.filter(lambda ex: ex["context"] not in needle_ctx)
    if args.max_examples is not None and args.max_examples < len(train_data):
        train_data = train_data.select(range(args.max_examples))
    print(f"Training on {len(train_data)} examples from langs: {args.data_langs}")

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )

    formatted = train_data.map(
        lambda ex: format_prompt_manual(ex, tokenizer),
        remove_columns=train_data.column_names,
    )

    training_args = TrainingArguments(
        output_dir="tmp",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        optim="adamw_torch",
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        seed=args.seed,
    )

    trainer = SFTTrainer(model=peft_model, train_dataset=formatted, args=training_args)
    trainer.train()

    safe = args.model_id.split("/")[-1]
    langs_tag = "_".join(args.data_langs)
    out_path = args.out or f"./models/{safe}_finetuned_{langs_tag}"
    trainer.save_model(out_path)
    print(f"Saved adapter -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--data_langs", nargs="+", default=["en"],
                   help="Training languages. 'en' = SQuAD train split; others = XQuAD validation.")
    p.add_argument("--out", default=None, help="Output adapter path (overrides default naming).")
    p.add_argument("--exclude_needle_pool", action="store_true",
                   help="Drop items whose paragraph appears among the first 200 (needle) items. XQuAD only.")
    p.add_argument("--seed", type=int, default=42,
                   help="Training seed (torch and Trainer); 42 for every adapter in the main results.")
    p.add_argument("--max_examples", type=int, default=None,
                   help="Cap training set size (for data efficiency experiments).")
    main(p.parse_args())
