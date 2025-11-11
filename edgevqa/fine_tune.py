import argparse
import wandb
from trl import SFTConfig, SFTTrainer
from edgevqa.constants import HF_DATASET_ROOT_PATH, MODEL_ID, WANDB_PROJECT
from edgevqa.data_utils import load_vizwiz_hf, map_to_messages, make_sft_collate_fn
from edgevqa.modeling import load_model_and_processor, build_lora, attach_lora


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=HF_DATASET_ROOT_PATH)
    ap.add_argument("--output_dir", default="checkpoints/edgevqa_sft")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--per_device_train_bs", type=int, default=1)
    ap.add_argument("--per_device_eval_bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--report_to", default="wandb")  # or "none"
    return ap.parse_args()

def main():
    args = parse_args()

    # 1) Load your on-disk HF dataset
    ds = load_vizwiz_hf(args.dataset_root)

    # 2) Convert to chat-format lists the TRL trainer expects
    train_messages = map_to_messages(ds["train"])
    eval_messages  = map_to_messages(ds["val"]) if "val" in ds else None

    # 3) Model + LoRA
    model, processor = load_model_and_processor(MODEL_ID, load_in_4bit=True, bf16=True)
    peft_cfg = build_lora(r=8, alpha=16, dropout=0.05, target_modules=("q_proj","v_proj"))
    model = attach_lora(model, peft_cfg)

    # 4) Collator that applies chat template + masks image tokens
    collate_fn = make_sft_collate_fn(processor)

    # 5) Trainer config
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_bs,
        per_device_eval_batch_size=args.per_device_eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        logging_steps=10,
        eval_steps=args.eval_steps,
        eval_strategy="steps" if eval_messages is not None else "no",
        save_strategy="steps",
        save_steps=args.save_steps,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        load_best_model_at_end=eval_messages is not None,
        bf16=True,
        tf32=True,
        max_grad_norm=0.3,
        warmup_ratio=args.warmup_ratio,
        report_to=None if args.report_to == "none" else args.report_to,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="",  # unused; we pass collator & pre-formatted messages
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    training_args.remove_unused_columns = False

    # 6) Optional W&B
    if args.report_to == "wandb":
        wandb.init(project=WANDB_PROJECT, config=training_args)

    # 7) Train
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_messages,
        eval_dataset=eval_messages,
        data_collator=collate_fn,
        peft_config=peft_cfg,
        processing_class=processor.tokenizer,
    )
    trainer.train()

    # 8) Save
    model.save_pretrained(args.output_dir, max_shard_size="4GB")
    processor.tokenizer.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()
