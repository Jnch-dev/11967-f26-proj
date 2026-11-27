"""Shared assistant answer boundary, candidate inventory, and log-prob scoring for complete readings."""
import math
import time

import torch
import torch.nn.functional as F


def prompt_ids(tokenizer, prompt):
    """Return unpadded token IDs up to the first assistant answer token (exclusive).

    The caller supplies the complete evaluation prompt as the user message.
    The checkpoint tokenizer wraps it with the same chat template and assistant
    generation prefix used by ChatModel.generate_batch, with thinking disabled.
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], enable_thinking=False,
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )


def answer_example(tokenizer, prefix, reading):
    """Append a canonical pinyin reading to the prompt token IDs in prefix.

    Return input_ids and aligned labels. Prompt labels are -100 (ignored by
    cross-entropy). Supervise the reading and one assistant end-of-turn token.
    """
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an assistant end-of-turn token")
    answer = [*tokenizer.encode(reading, add_special_tokens=False), tokenizer.eos_token_id]
    return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}


def pad_answers(examples, pad_id):
    """Collate a nonempty list of answer_example records into right-padded tensors.

    All three tensors have shape [examples, longest sequence]. Padding uses
    pad_id in input_ids, zero in attention_mask, and -100 in labels.
    """
    width = max(len(ex["input_ids"]) for ex in examples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for ex in examples:
        length = len(ex["input_ids"])
        padding = width - length
        batch["input_ids"].append(ex["input_ids"] + [pad_id] * padding)
        batch["attention_mask"].append([1] * length + [0] * padding)
        batch["labels"].append(ex["labels"] + [-100] * padding)
    return {key: torch.tensor(values) for key, values in batch.items()}


def candidates_for_char(char, dictionary, train_counts):
    """Return sorted canonical candidate readings for char from CC-CEDICT union train."""
    dict_readings = dictionary.get(char, ()) if dictionary else ()
    train_readings = train_counts.get(char, ()) if train_counts else ()
    return sorted(set(dict_readings) | set(train_readings))


def build_candidate_inventory(dictionary, train_counts):
    """Build per-character candidate reading lists from CC-CEDICT union train."""
    chars = sorted(set(dictionary or ()) | set(train_counts or ()))
    return {char: candidates_for_char(char, dictionary, train_counts) for char in chars}


def softmax_scores(score_map):
    """Return numerically stable softmax probabilities for a mapping of reading -> score."""
    if not score_map:
        return {}
    peak = max(score_map.values())
    weights = {reading: math.exp(score - peak) for reading, score in score_map.items()}
    total = sum(weights.values())
    return {reading: weight / total for reading, weight in weights.items()}


def argmax_reading(score_map):
    """Return the highest-scoring reading, breaking ties deterministically by sorted reading."""
    if not score_map:
        return None
    return max(sorted(score_map), key=score_map.__getitem__)


def _sync_model_device(model):
    device_type = model.device.type
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def score_candidate_batch(model, tokenizer, prompts, candidates_per_prompt, *, seq_batch_size=None):
    """Score complete candidate readings by summed token log-probability (including EOS).

    Uses the exact same chat-template boundary and answer_example labeling as LoRA.
    Returns (option_logits_per_prompt, prompt_tokens, elapsed_seconds).
    """
    if len(prompts) != len(candidates_per_prompt):
        raise ValueError("prompts and candidates_per_prompt must have equal length")
    chunk_size = len(prompts) if seq_batch_size is None else seq_batch_size
    if chunk_size < 1:
        raise ValueError("seq_batch_size must be positive")
    if not prompts:
        return [], [], 0.0

    prefixes = [prompt_ids(tokenizer, prompt) for prompt in prompts]
    if any(len(prefix) < 1 for prefix in prefixes):
        raise ValueError("Each tokenized prompt prefix must contain at least one token")
    prompt_tokens = [len(prefix) for prefix in prefixes]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("The tokenizer must define pad_token_id or eos_token_id")

    flat_items = []
    for row_idx, (prefix, candidates) in enumerate(zip(prefixes, candidates_per_prompt, strict=True)):
        for reading in candidates:
            flat_items.append((row_idx, reading, answer_example(tokenizer, prefix, reading)))

    option_logits = [{} for _ in prompts]
    if not flat_items:
        return option_logits, prompt_tokens, 0.0

    elapsed = 0.0
    for start in range(0, len(flat_items), chunk_size):
        chunk = flat_items[start:start + chunk_size]
        batch = pad_answers([item[2] for item in chunk], pad_id)
        input_ids = batch["input_ids"].to(model.device)
        attention_mask = batch["attention_mask"].to(model.device)
        labels = batch["labels"].to(model.device)
        shifted_labels = labels[:, 1:]
        valid = shifted_labels != -100
        targets = shifted_labels[valid]
        positions = F.pad(valid, (0, 1), value=False)

        _sync_model_device(model)
        t0 = time.perf_counter()
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=positions,
            use_cache=False,
        ).logits
        token_logp = -F.cross_entropy(logits.float(), targets, reduction="none")
        counts = valid.sum(dim=1)
        row_ids = torch.arange(len(chunk), device=valid.device).repeat_interleave(counts)
        seq_logp = torch.zeros(len(chunk), dtype=torch.float32, device=valid.device)
        seq_logp.scatter_add_(0, row_ids, token_logp)
        _sync_model_device(model)
        elapsed += time.perf_counter() - t0

        for (row_idx, reading, _), value in zip(chunk, seq_logp.tolist(), strict=True):
            option_logits[row_idx][reading] = float(value)

    return option_logits, prompt_tokens, elapsed
