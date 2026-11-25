"""Shared assistant answer boundary and causal-LM labels for complete readings."""
import torch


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
