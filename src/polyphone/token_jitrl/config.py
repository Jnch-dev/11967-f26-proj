"""Validated Pydantic JSON configuration schemas for token-level JitRL runs and sweeps."""
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from polyphone.jitrl import PoolingLiteral, SliceLiteral, SplitLiteral
from polyphone.token_jitrl.decoding import QBackupLiteral, TokenModeLiteral

CandidateSourceLiteral = Literal["cedict_union_train", "train_only"]


class TokenJitRLConfigFile(BaseModel):
    """Validated JSON configuration for a single token-level JitRL or control run."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    out_dir: Path
    split: SplitLiteral = "pilot"
    pilot_dir: Path = Path("data")
    train_dir: Path = Path("external/g2pM/data")
    limit: PositiveInt | None = None
    cedict: Path = Path("data/cedict.txt.gz")

    # Base LLM source: provide offline Stage-1 token_scores OR online model checkpoint.
    token_scores: Path | None = None
    model: str | None = None
    revision: str = "main"
    adapter: Path | None = None
    batch_size: PositiveInt = 32
    dict_in_prompt: bool = True
    tokenizer_path: str | None = None

    # Retriever settings (sentence-only similarity weights reused across token steps).
    retriever_cache: Path | None = None
    retriever_model: str | None = None
    retriever_revision: str | None = None
    retriever_pooling: PoolingLiteral | None = None
    retriever_mark_target: bool | None = None
    retriever_query_instruction: str | None = None
    retriever_batch_size: PositiveInt = 256

    # Token-level JitRL hyperparameters.
    mode: TokenModeLiteral = "jitrl"
    constrain_to_trie: bool = True
    candidate_source: CandidateSourceLiteral = "cedict_union_train"
    max_new_tokens: PositiveInt = 16
    weighting: Literal["similarity", "uniform"] = "similarity"
    temperature: PositiveFloat | None = None
    beta: float | None = Field(default=None, ge=0.0)
    q_backup: QBackupLiteral = "max"
    epsilon: float = Field(default=0.05, ge=0.0)
    beam_size: PositiveInt = 1
    log_top_neighbors: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_combinations(self):
        if not self.constrain_to_trie:
            if self.mode == "memory_only":
                raise ValueError("constrain_to_trie=False requires an LLM mode ('jitrl' or 'tone_only')")
            if self.token_scores is not None or self.model is None:
                raise ValueError(
                    "constrain_to_trie=False requires online model decoding (set model=..., omit token_scores)"
                )
            if self.beam_size != 1:
                raise ValueError("constrain_to_trie=False currently supports greedy decoding (beam_size=1)")
        elif self.candidate_source != "cedict_union_train" and self.token_scores is not None:
            raise ValueError(
                "Stage-1 token_scores use candidate_source='cedict_union_train'; use online model for 'train_only'"
            )

        if self.mode in ("jitrl", "tone_only"):
            if self.beta is None:
                raise ValueError(f"mode={self.mode!r} requires beta (>= 0)")
            has_offline = self.token_scores is not None
            has_online = self.model is not None
            if has_offline == has_online:
                raise ValueError(
                    f"mode={self.mode!r} requires exactly one of token_scores (offline) or model (online)"
                )
            if has_offline and self.adapter is not None:
                raise ValueError("adapter applies only to online model decoding, not offline token_scores")
        else:
            if self.beta is not None:
                raise ValueError("mode='memory_only' must omit beta (set to null)")
            if self.model is not None or self.adapter is not None:
                raise ValueError("mode='memory_only' does not run an LLM model")
            if self.token_scores is None and self.tokenizer_path is None:
                raise ValueError(
                    "mode='memory_only' requires either token_scores or tokenizer_path to build candidate tries"
                )
            if self.beam_size != 1:
                raise ValueError("mode='memory_only' only supports greedy decoding (beam_size=1)")

        retriever_fields = (
            self.retriever_cache,
            self.retriever_model,
            self.retriever_revision,
            self.retriever_pooling,
            self.retriever_mark_target,
            self.retriever_query_instruction,
        )
        if self.weighting == "similarity":
            if self.temperature is None:
                raise ValueError("weighting='similarity' requires temperature (> 0)")
        else:
            if self.temperature is not None:
                raise ValueError("weighting='uniform' must omit temperature (set to null)")
            if any(value is not None for value in retriever_fields):
                raise ValueError("weighting='uniform' does not use retriever_* fields")
        return self


class TokenJitRLSweepConfigFile(BaseModel):
    """Validated JSON configuration for sweeping token-level JitRL hyperparameters and ablations."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    out_dir: Path
    split: SplitLiteral = "pilot"
    pilot_dir: Path = Path("data")
    train_dir: Path = Path("external/g2pM/data")
    limit: PositiveInt | None = None
    cedict: Path = Path("data/cedict.txt.gz")
    token_scores: Path

    retriever_cache: Path | None = None
    retriever_model: str | None = None
    retriever_revision: str | None = None
    retriever_pooling: PoolingLiteral | None = None
    retriever_mark_target: bool | None = None
    retriever_query_instruction: str | None = None
    retriever_batch_size: PositiveInt = 256

    temperatures: list[PositiveFloat] = Field(min_length=1)
    betas: list[Annotated[float, Field(ge=0.0)]] = Field(min_length=1)
    epsilons: list[Annotated[float, Field(ge=0.0)]] = Field(default=[0.05], min_length=1)
    q_backups: list[QBackupLiteral] = Field(default=["max", "sum"], min_length=1)
    beam_sizes: list[PositiveInt] = Field(default=[1, 5], min_length=1)

    include_beta_zero_controls: bool = True
    include_uniform_control: bool = True
    include_memory_only_control: bool = True
    include_tone_only_ablation: bool = True
    select_arm: str = "token_jitrl_greedy_max"
    select_metric: SliceLiteral = "overall"
    save_best_predictions: bool = True
    log_top_neighbors: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_grids(self):
        for name in ("temperatures", "betas", "epsilons", "q_backups", "beam_sizes"):
            vals = getattr(self, name)
            if len(set(vals)) != len(vals):
                raise ValueError(f"{name} must not contain duplicates")
        return self
