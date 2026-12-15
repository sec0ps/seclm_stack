#!/usr/bin/env python3
"""bf16 LoRA SFT of a Qwen3.5 / Qwen3.6 model on chat-format JSONL with Unsloth, then GGUF export."""
from __future__ import annotations

import argparse
from pathlib import Path

from unsloth import FastLanguageModel  # import before transformers/trl so Unsloth patches load
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="HF id; Qwen/Qwen3.6-27B needs ~56 GB+")
    ap.add_argument("--train", type=Path, default=Path("data/jsonl/train.jsonl"))
    ap.add_argument("--eval", type=Path, default=Path("data/jsonl/eval.jsonl"))
    ap.add_argument("--out", type=Path, required=True, help="run directory, e.g. train/runs/sec-9b-v1")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--optim", default="adamw_8bit", help="adamw_torch if bitsandbytes fails (some ROCm builds)")
    ap.add_argument("--gguf", default="q8_0", help="q4_k_m | q5_k_m | q8_0 | f16 | none")
    args = ap.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq,
        load_in_4bit=False,  # Unsloth: QLoRA not recommended for the Qwen3.5/3.6 architecture
        load_in_16bit=True,
        full_finetuning=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        target_modules=TARGETS,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        max_seq_length=args.max_seq,
    )

    def to_text(batch: dict) -> dict:
        return {
            "text": [
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                for msgs in batch["messages"]
            ]
        }

    ds = load_dataset("json", data_files={"train": str(args.train), "eval": str(args.eval)})
    ds = ds.map(to_text, batched=True, remove_columns=ds["train"].column_names)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            optim=args.optim,
            bf16=True,
            logging_steps=5,
            eval_strategy="steps",
            eval_steps=25,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            output_dir=str(args.out / "checkpoints"),
            report_to="none",
            seed=3407,
            dataset_num_proc=1,
        ),
    )
    # Loss only on assistant tokens: the model learns your answers, not to echo prompts.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.train()

    model.save_pretrained(str(args.out / "lora"))
    tokenizer.save_pretrained(str(args.out / "lora"))
    if args.gguf != "none":
        model.save_pretrained_gguf(str(args.out / "gguf"), tokenizer, quantization_method=args.gguf)
    print(f"done: adapter at {args.out / 'lora'}, gguf at {args.out / 'gguf'}")


if __name__ == "__main__":
    main()
