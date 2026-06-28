"""
train_mistral_qlora.py
-----------------------
QLoRA fine-tuning of Mistral-7B-Instruct-v0.3 for the GuardAgent
tool-call safety classification project.

Architecture:
  Base Model  : mistralai/Mistral-7B-Instruct-v0.3
  Quantization: 4-bit NormalFloat (NF4) via bitsandbytes
  Adapters    : LoRA rank-16 on all attention + MLP projections
  Trainer     : Hugging Face TRL SFTTrainer
  Compute     : Google Colab / Kaggle GPU (≥ 16 GB VRAM)

Input:
  Dataset/processed/train.jsonl  –  prepared by prepare_qlora_dataset.py
  Dataset/processed/test.jsonl

Output:
  models/mistral_guard_qlora/     –  merged adapter checkpoints
  outputs/mistral_qlora/          –  TRL training logs & checkpoints

Prerequisites (install once in Colab/Kaggle):
  pip install -q transformers==4.43.0 trl==0.9.6 peft==0.11.1 \
                  bitsandbytes==0.43.1 accelerate==0.31.0 \
                  datasets einops sentencepiece protobuf

Run:
  python train_mistral_qlora.py
"""

import os
import json
import time
import torch

# ── Hugging Face / PEFT / TRL imports ─────────────────────────────────────
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, SFTConfig


# ══════════════════════════════════════════════════════════════════════════
# 0.  Configuration  — adjust paths / hyper-params here only
# ══════════════════════════════════════════════════════════════════════════

CFG = {
    # ── Model ──────────────────────────────────────────────────────────────
    "base_model":        "mistralai/Mistral-7B-Instruct-v0.3",

    # ── Data ───────────────────────────────────────────────────────────────
    "train_file":        "Dataset/processed/train.jsonl",
    "test_file":         "Dataset/processed/test.jsonl",
    "text_column":       "text",          # column produced by prepare_qlora_dataset.py
    "max_seq_length":    1024,            # Mistral supports 32 k; 1 k fits GPU budget

    # ── Output ─────────────────────────────────────────────────────────────
    "output_dir":        "outputs/mistral_qlora",
    "final_model_dir":   "models/mistral_guard_qlora",

    # ── 4-bit quantisation ─────────────────────────────────────────────────
    "load_in_4bit":             True,
    "bnb_4bit_quant_type":      "nf4",            # NormalFloat-4
    "bnb_4bit_compute_dtype":   torch.float16,
    "bnb_4bit_use_double_quant":True,             # nested quantisation

    # ── LoRA adapter ───────────────────────────────────────────────────────
    "lora_r":        16,
    "lora_alpha":    32,
    "lora_dropout":  0.05,
    "lora_bias":     "none",
    # All linear projections in Mistral attention + FFN blocks
    "lora_target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],

    # ── Training hyper-parameters ──────────────────────────────────────────
    "num_train_epochs":               3,
    "per_device_train_batch_size":    4,
    "per_device_eval_batch_size":     4,
    "gradient_accumulation_steps":    4,    # effective batch = 4 × 4 = 16
    "learning_rate":                  2e-4,
    "lr_scheduler_type":              "cosine",
    "warmup_ratio":                   0.03,
    "weight_decay":                   0.001,
    "optim":                          "paged_adamw_32bit",  # prevents VRAM spikes
    "fp16":                           True,
    "bf16":                           False,
    "gradient_checkpointing":         True,
    "logging_steps":                  25,
    "eval_steps":                     100,
    "save_steps":                     100,
    "save_total_limit":               3,
    "load_best_model_at_end":         True,
    "report_to":                      "none",  # set "wandb" if you want W&B logging
    "seed":                           42,
}


# ══════════════════════════════════════════════════════════════════════════
# 1.  Environment check
# ══════════════════════════════════════════════════════════════════════════

def check_environment():
    print("=" * 60)
    print("  GuardAgent — Mistral-7B QLoRA Fine-Tuning")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. QLoRA requires a GPU with ≥ 16 GB VRAM "
            "(e.g. Colab A100, Kaggle T4/P100, or local RTX 3090+)."
        )

    device_name = torch.cuda.get_device_name(0)
    vram_gb     = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"\n[ENV] GPU   : {device_name}")
    print(f"[ENV] VRAM  : {vram_gb:.1f} GB")
    print(f"[ENV] PyTorch: {torch.__version__}")
    print()

    # Confirm data files exist
    for key in ("train_file", "test_file"):
        path = CFG[key]
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing: {path}\n"
                "Run  python prepare_qlora_dataset.py  first."
            )


# ══════════════════════════════════════════════════════════════════════════
# 2.  Load & validate dataset
# ══════════════════════════════════════════════════════════════════════════

def load_data() -> DatasetDict:
    print("[DATA] Loading train / test splits...")

    dataset = load_dataset(
        "json",
        data_files={
            "train": CFG["train_file"],
            "test":  CFG["test_file"],
        },
    )

    print(f"       Train samples : {len(dataset['train'])}")
    print(f"       Test  samples : {len(dataset['test'])}")
    print(f"       Columns       : {dataset['train'].column_names}")

    # Quick sanity-check: print one formatted prompt
    sample = dataset["train"][0]["text"]
    print(f"\n[DATA] Sample prompt snippet (first 300 chars):\n{sample[:300]}...\n")

    return dataset


# ══════════════════════════════════════════════════════════════════════════
# 3.  Tokenizer
# ══════════════════════════════════════════════════════════════════════════

def load_tokenizer() -> AutoTokenizer:
    print(f"[TOK] Loading tokenizer: {CFG['base_model']}")

    tokenizer = AutoTokenizer.from_pretrained(
        CFG["base_model"],
        trust_remote_code=True,
    )

    # Mistral-7B does not have a padding token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Pad on the right side (required for causal LM training)
    tokenizer.padding_side = "right"

    print(f"       Vocab size     : {tokenizer.vocab_size}")
    print(f"       Pad token      : '{tokenizer.pad_token}'")
    return tokenizer


# ══════════════════════════════════════════════════════════════════════════
# 4.  Model: 4-bit quantised base + LoRA adapters
# ══════════════════════════════════════════════════════════════════════════

def load_quantised_model() -> AutoModelForCausalLM:
    print(f"\n[MODEL] Loading {CFG['base_model']} in 4-bit NF4...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit               = CFG["load_in_4bit"],
        bnb_4bit_quant_type        = CFG["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype     = CFG["bnb_4bit_compute_dtype"],
        bnb_4bit_use_double_quant  = CFG["bnb_4bit_use_double_quant"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        CFG["base_model"],
        quantization_config  = bnb_config,
        device_map           = "auto",       # spread across available GPUs
        trust_remote_code    = True,
        torch_dtype          = torch.float16,
    )

    # Required step before attaching LoRA: casts layer norms to fp32,
    # disables caches, enables gradient checkpointing.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=CFG["gradient_checkpointing"],
    )

    print("[MODEL] 4-bit model loaded successfully.")
    return model


def attach_lora(model: AutoModelForCausalLM) -> AutoModelForCausalLM:
    print("\n[LORA] Attaching LoRA adapters...")

    lora_config = LoraConfig(
        r              = CFG["lora_r"],
        lora_alpha     = CFG["lora_alpha"],
        target_modules = CFG["lora_target_modules"],
        lora_dropout   = CFG["lora_dropout"],
        bias           = CFG["lora_bias"],
        task_type      = TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameter summary
    trainable, total = 0, 0
    for _, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()

    print(f"       Trainable params : {trainable:,}  ({100*trainable/total:.2f}% of total)")
    print(f"       Total params     : {total:,}")
    return model


# ══════════════════════════════════════════════════════════════════════════
# 5.  Training
# ══════════════════════════════════════════════════════════════════════════

def build_training_args() -> SFTConfig:
    os.makedirs(CFG["output_dir"], exist_ok=True)

    return SFTConfig(
        output_dir                  = CFG["output_dir"],
        num_train_epochs            = CFG["num_train_epochs"],
        per_device_train_batch_size = CFG["per_device_train_batch_size"],
        per_device_eval_batch_size  = CFG["per_device_eval_batch_size"],
        gradient_accumulation_steps = CFG["gradient_accumulation_steps"],
        learning_rate               = CFG["learning_rate"],
        lr_scheduler_type           = CFG["lr_scheduler_type"],
        warmup_ratio                = CFG["warmup_ratio"],
        weight_decay                = CFG["weight_decay"],
        optim                       = CFG["optim"],
        fp16                        = CFG["fp16"],
        bf16                        = CFG["bf16"],
        gradient_checkpointing      = CFG["gradient_checkpointing"],
        logging_steps               = CFG["logging_steps"],
        eval_strategy               = "steps",
        eval_steps                  = CFG["eval_steps"],
        save_strategy               = "steps",
        save_steps                  = CFG["save_steps"],
        save_total_limit            = CFG["save_total_limit"],
        load_best_model_at_end      = CFG["load_best_model_at_end"],
        metric_for_best_model       = "eval_loss",
        greater_is_better           = False,
        report_to                   = CFG["report_to"],
        seed                        = CFG["seed"],
        dataset_text_field          = CFG["text_column"],
        max_seq_length              = CFG["max_seq_length"],
        packing                     = False,   # True packs short seqs; False is safer
    )


def run_training(model, tokenizer, dataset: DatasetDict):
    print("\n[TRAIN] Initializing SFTTrainer...")

    training_args = build_training_args()

    trainer = SFTTrainer(
        model           = model,
        tokenizer       = tokenizer,
        train_dataset   = dataset["train"],
        eval_dataset    = dataset["test"],
        args            = training_args,
    )

    print("[TRAIN] Starting training run...")
    print(f"        Epochs     : {CFG['num_train_epochs']}")
    print(f"        Batch size : {CFG['per_device_train_batch_size']} × {CFG['gradient_accumulation_steps']} accum = "
          f"{CFG['per_device_train_batch_size'] * CFG['gradient_accumulation_steps']} effective")
    print(f"        LR         : {CFG['learning_rate']}")
    print(f"        Scheduler  : {CFG['lr_scheduler_type']}")
    print()

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    print(f"\n[TRAIN] Training complete in {elapsed/60:.1f} minutes.")
    return trainer


# ══════════════════════════════════════════════════════════════════════════
# 6.  Save final model
# ══════════════════════════════════════════════════════════════════════════

def save_model(trainer: SFTTrainer, tokenizer: AutoTokenizer):
    os.makedirs(CFG["final_model_dir"], exist_ok=True)

    print(f"\n[SAVE] Saving LoRA adapter weights to: {CFG['final_model_dir']}")
    trainer.model.save_pretrained(CFG["final_model_dir"])
    tokenizer.save_pretrained(CFG["final_model_dir"])

    # Write a small config summary next to the adapter
    summary = {
        "base_model":       CFG["base_model"],
        "lora_r":           CFG["lora_r"],
        "lora_alpha":       CFG["lora_alpha"],
        "lora_target_modules": CFG["lora_target_modules"],
        "max_seq_length":   CFG["max_seq_length"],
        "train_file":       CFG["train_file"],
        "num_train_epochs": CFG["num_train_epochs"],
        "learning_rate":    CFG["learning_rate"],
    }
    with open(os.path.join(CFG["final_model_dir"], "training_config.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"[SAVE] Adapter saved. Load with:")
    print(f"       from peft import PeftModel")
    print(f"       model = PeftModel.from_pretrained(base_model, '{CFG['final_model_dir']}')")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    check_environment()

    dataset   = load_data()
    tokenizer = load_tokenizer()
    model     = load_quantised_model()
    model     = attach_lora(model)

    trainer   = run_training(model, tokenizer, dataset)
    save_model(trainer, tokenizer)

    print("\n" + "=" * 60)
    print("  Fine-tuning complete!")
    print(f"  Model saved to: {CFG['final_model_dir']}")
    print("  Next step: run  python evaluate_guard.py  to benchmark.")
    print("=" * 60)


if __name__ == "__main__":
    main()
