"""Train a text-only Qwen LoRA adapter on CPP and select it by dev answer loss."""
import json
import os
import time
from pathlib import Path
from typing import Annotated, Literal
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, StringConstraints
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Trainer, TrainingArguments, set_seed

from polyphone.candidates import answer_example, pad_answers, prompt_ids
from polyphone.cedict import load_cedict
from polyphone.cpp_data import held_out_indices, load
from polyphone.examples import PROMPT, QUERY, mark_sentence, optional_rag_context
from polyphone.scoring import strict_reading

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


class LoraConfigFile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    out_dir: Path
    train_dir: Path = Path("external/g2pM/data")
    pilot_dir: Path = Path("data")
    cedict: Path | None = None
    train_split: Literal["train", "pilot"] = "train"
    validation_split: Literal["dev", "pilot_val"] = "dev"
    run_name: str | None = None
    wandb_project: str = Field(default_factory=lambda: os.getenv("WANDB_PROJECT", "cpp-polyphone"))
    lora_rank: PositiveInt = 16
    lora_alpha: PositiveInt = 32
    lora_dropout: float = Field(default=0.05, ge=0, le=1)
    target_modules: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(
        default=["q_proj", "v_proj", "in_proj_qkv"], min_length=1
    )
    kl_weight: float = Field(default=0.0, ge=0)
    epochs: PositiveInt = 3
    batch_size: PositiveInt = 1
    eval_batch_size: PositiveInt = 4
    gradient_accumulation: PositiveInt = 16
    lr_scheduler_type: Literal["cosine", "linear"] = "cosine"
    weight_decay: float = Field(default=0.0, ge=0)
    warmup_ratio: float = Field(default=0.05, ge=0, lt=1)
    learning_rate: PositiveFloat = 1e-4
    seed: int = 42


@dataclass
class LoraTrainingArguments(TrainingArguments):
    # TrainingArguments fields are recorded by the Trainer W&B integration.
    kl_weight: float = 0.0


class AnswerTrainer(Trainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # compute_loss normalizes by the answer-token count across accumulated microbatches.
        self.model_accepts_loss_kwargs = True
        self.loss_totals = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute the scalar loss for one batch from pad_answers.

        During training, model scores the gold answer tokens. Divide the summed
        cross-entropy and weighted KL by num_items_in_batch (the answer-token count
        across accumulated microbatches), or by this batch's count when omitted.
        Evaluation uses the model's supervised loss for checkpoint selection.
        With return_outputs=True, also return the model output alongside the loss.
        """
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        labels = inputs["labels"]
        valid = labels[:, 1:] != -100
        targets = labels[:, 1:][valid]
        # The hidden state at t predicts the label at t+1.
        positions = F.pad(valid, (0, 1), value=False)
        features = {k: v for k, v in inputs.items() if k != "labels"}
        features.update(logits_to_keep=positions, use_cache=False)

        if self.args.kl_weight:
            reference = self.accelerator.unwrap_model(model)
            with torch.no_grad(), reference.disable_adapter():
                reference.eval()
                try:
                    base_logp = reference(**features).logits.float().log_softmax(-1)
                finally:
                    reference.train()

        outputs = model(**features)
        logp = outputs.logits.float().log_softmax(-1)
        ce = F.nll_loss(logp, targets, reduction="sum")
        kl = ce.new_zeros(())
        if self.args.kl_weight:
            # Forward KL(base || adapter), in nats, across the full vocabulary.
            kl = F.kl_div(logp, base_logp, reduction="sum", log_target=True)
        totals = torch.stack((ce.detach(), kl.detach(), valid.sum()))
        self.loss_totals = totals if self.loss_totals is None else self.loss_totals + totals

        denominator = targets.numel() if num_items_in_batch is None else num_items_in_batch
        if isinstance(denominator, torch.Tensor):
            denominator = denominator.flatten()[0]
        loss = (ce + self.args.kl_weight * kl) / denominator
        if self.args.average_tokens_across_devices and num_items_in_batch is not None:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        """Send Trainer metrics and token-averaged CE and KL to logging callbacks.

        logs contains metrics for the current reporting interval. start_time is the
        optional Trainer timestamp. Reporting consumes the interval's loss totals.
        """
        if "loss" in logs and self.loss_totals is not None:
            ce, kl, count = self.accelerator.reduce(self.loss_totals, reduction="sum").tolist()
            logs = {**logs, "answer_ce": ce / count, "answer_kl": kl / count}
            self.loss_totals = None
        super().log(logs, start_time)


def encode_rows(rows, tokenizer, dictionary=None):
    """Convert CPP (sentence, position, character, gold reading) rows to training examples.

    Use the base zero-shot instruction (plus optional CC-CEDICT <RAG> context when
    dictionary is provided) and the marked sentence as the user message.
    Return one unpadded input_ids/labels record per row with its gold pinyin answer.
    """
    examples = []
    for sentence, position, char, label in rows:
        rag_context = optional_rag_context(char, dictionary.get(char)) if dictionary is not None else ""
        prompt = PROMPT + rag_context + QUERY.format(
            marked_sentence=mark_sentence(sentence, position, char)
        )
        reading = strict_reading(label)
        if reading is None:
            raise ValueError(f"Invalid CPP reading {label!r}")
        examples.append(answer_example(tokenizer, prompt_ids(tokenizer, prompt), reading))
    return examples


def train_lora(args: LoraConfigFile):
    """Fit the adapter using the splits and hyperparameters in the validated config.

    Report losses to W&B and write checkpoints, best_adapter/, run_config.json,
    and summary.json under args.out_dir. Results are written to disk.
    """
    set_seed(args.seed)
    train = load(args.pilot_dir if args.train_split == "pilot" else args.train_dir, args.train_split)
    dev = load(args.pilot_dir if args.validation_split == "pilot_val" else args.train_dir, args.validation_split)
    initial_dev_size = len(dev)
    if args.train_split == "pilot" and args.validation_split == "dev":
        dev = [dev[i] for i in held_out_indices(dev, train)]
    if not train or not dev:
        raise ValueError("training and validation splits must both contain examples")

    dictionary = load_cedict(args.cedict) if args.cedict else None
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Keep stored rows in split order. Trainer’s DataLoader shuffles training indices each epoch.
    train_data = encode_rows(train, tokenizer, dictionary=dictionary)
    eval_data = encode_rows(dev, tokenizer, dictionary=dictionary)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype="auto")
    base.config.use_cache = False
    adapter = LoraConfig(task_type="CAUSAL_LM", r=args.lora_rank, lora_alpha=args.lora_alpha,
                         lora_dropout=args.lora_dropout, bias="none", target_modules=args.target_modules)
    model = get_peft_model(base, adapter, revision=REVISION)
    trainable, total = model.get_nb_trainable_parameters()
    os.environ["WANDB_PROJECT"] = args.wandb_project
    training_args = LoraTrainingArguments(
        kl_weight=args.kl_weight,
        output_dir=str(args.out_dir), run_name=args.run_name or args.out_dir.name, report_to=["wandb"],
        num_train_epochs=args.epochs, learning_rate=args.learning_rate, warmup_steps=args.warmup_ratio,
        optim="adamw_torch", lr_scheduler_type=args.lr_scheduler_type, weight_decay=args.weight_decay,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation, activation_checkpointing=True,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_steps=1, eval_strategy="epoch", save_strategy="epoch", prediction_loss_only=True, label_names=["labels"],
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=2, include_num_input_tokens_seen="non_padding", seed=args.seed, data_seed=args.seed,
    )
    trainer = AnswerTrainer(
        model=model, args=training_args, train_dataset=train_data, eval_dataset=eval_data,
        processing_class=tokenizer, data_collator=partial(pad_answers, pad_id=tokenizer.pad_token_id),
    )
    config = dict(learning_rate=args.learning_rate, weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
                  validation_split=args.validation_split, kl_weight=args.kl_weight,
                  wandb_project=args.wandb_project, run_name=training_args.run_name,
                  lr_scheduler_type=args.lr_scheduler_type,
                  model=MODEL, revision=REVISION, train_split=args.train_split,
                  train_rows=len(train), dev_rows=len(dev), excluded_dev_rows=initial_dev_size - len(dev),
                  cedict=str(args.cedict) if args.cedict else None,
                  prompt_template=(PROMPT + "{rag_context}" + QUERY) if args.cedict else (PROMPT + QUERY),
                  answer_eos_token_id=tokenizer.eos_token_id, seed=args.seed,
                  trainable_parameters=trainable, total_parameters=total, target_modules=args.target_modules,
                  rank=adapter.r, alpha=adapter.lora_alpha, dropout=adapter.lora_dropout,
                  train_input_tokens_per_epoch=sum(len(ex["input_ids"]) for ex in train_data),
                  train_answer_tokens_per_epoch=sum(sum(i != -100 for i in ex["labels"]) for ex in train_data))
    if trainer.is_world_process_zero():
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
        model.print_trainable_parameters()
    start = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - start
    trainer.save_model(str(args.out_dir / "best_adapter"))
    if trainer.is_world_process_zero():
        # Keep the base model's stop tokens and include the supervised chat terminator.
        stop_ids = model.generation_config.eos_token_id
        stop_ids = [stop_ids] if isinstance(stop_ids, int) else list(stop_ids or [])
        if tokenizer.eos_token_id not in stop_ids:
            stop_ids.append(tokenizer.eos_token_id)
        GenerationConfig(eos_token_id=stop_ids).save_pretrained(args.out_dir / "best_adapter")
        summary = dict(**config, wall_clock_seconds=elapsed, training_tokens=trainer.state.num_input_tokens_seen,
                       best_checkpoint=trainer.state.best_model_checkpoint, best_dev_loss=trainer.state.best_metric,
                       **result.metrics)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
