"""Batched, text-only inference for chat models."""
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class ChatModel:
    max_new_tokens = 16
    enable_thinking = False
    do_sample = False

    def __init__(self, model_id, revision):
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        self.revision = getattr(config, "_commit_hash", None) or revision
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=self.revision, dtype="auto"
        ).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and torch.backends.mps.is_available():
            device = "mps"
        self.model.to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=self.revision, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _sync_device(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.model.device.type == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def generate_batch(self, prompts):
        chats = [[{"role": "user", "content": prompt}] for prompt in prompts]
        batch = self.tokenizer.apply_chat_template(
            chats, enable_thinking=self.enable_thinking, add_generation_prompt=True,
            tokenize=True, padding=True, return_tensors="pt", return_dict=True,
        ).to(self.model.device)
        prompt_tokens = batch.attention_mask.sum(dim=1).tolist()
        self._sync_device()
        start = time.perf_counter()
        output = self.model.generate(**batch, do_sample=self.do_sample, max_new_tokens=self.max_new_tokens)
        self._sync_device()
        elapsed = time.perf_counter() - start
        texts = self.tokenizer.batch_decode(
            output[:, batch.input_ids.shape[1]:], skip_special_tokens=True
        )
        return texts, prompt_tokens, elapsed

    def generate(self, prompts):
        texts, _, _ = self.generate_batch(prompts)
        return texts
