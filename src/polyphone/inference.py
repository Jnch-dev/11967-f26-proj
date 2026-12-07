"""Batched, text-only inference for chat models."""
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from polyphone.candidates import score_candidate_batch, score_candidate_tokens_batch

class ChatModel:
    max_new_tokens = 16
    enable_thinking = False
    do_sample = False

    def __init__(self, model_id, revision, adapter=None):
        """Load the model and tokenizer for evaluation, optionally applying a saved PEFT adapter."""
        if adapter:
            from peft import PeftConfig, PeftModel
            adapter_config = PeftConfig.from_pretrained(adapter)
            if adapter_config.base_model_name_or_path != model_id:
                raise ValueError("Adapter and requested base model differ")
            if revision != "main" and adapter_config.revision != revision:
                raise ValueError("Adapter and requested base revision differ")
            revision = adapter_config.revision
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        self.revision = getattr(config, "_commit_hash", None) or revision
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=self.revision, dtype="auto"
        ).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and torch.backends.mps.is_available():
            device = "mps"
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
            if (Path(adapter) / "generation_config.json").is_file():
                stops = GenerationConfig.from_pretrained(adapter).eos_token_id
                if stops is not None:
                    self.model.generation_config.eos_token_id = stops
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

    def generate_batch(self, prompts):
        """Generate one answer per prompt string, preserving input order.

        Return decoded answers, unpadded prompt lengths in tokens, and generation time in seconds.
        """
        texts, lengths, elapsed, _ = self.generate_batch_with_stops(prompts)
        return texts, lengths, elapsed

    @torch.inference_mode()
    def generate_batch_with_stops(self, prompts):
        """Also return the first generated EOS ID per row, or None if the token budget ran out."""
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
        generated = output[:, batch.input_ids.shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
        # Inspect generated IDs before decoding drops special tokens. After the first
        # stop, the remaining positions of a finished row are batch padding.
        stops = [next((token for token in row if token in stop_ids), None) for row in generated]
        texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return texts, prompt_tokens, elapsed, stops

    def score_candidates_batch(self, prompts, candidates_per_prompt, seq_batch_size=None):
        """Score each prompt's candidate readings by summed token log-probability (including EOS)."""
        return score_candidate_batch(
            self.model,
            self.tokenizer,
            prompts,
            candidates_per_prompt,
            seq_batch_size=seq_batch_size,
        )

    def score_candidate_tokens_batch(self, prompts, candidates_per_prompt, seq_batch_size=None):
        """Score each prompt's candidates and return summed + per-token log-probabilities."""
        return score_candidate_tokens_batch(
            self.model,
            self.tokenizer,
            prompts,
            candidates_per_prompt,
            seq_batch_size=seq_batch_size,
        )

    def generate(self, prompts):
        texts, _, _ = self.generate_batch(prompts)
        return texts
