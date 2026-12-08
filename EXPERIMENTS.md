# Experiment Log — Chinese Polyphone Disambiguation (CPP)

Living record of commands, measured results, and analysis for `Qwen/Qwen3.5-9B` and frozen retrieval encoders on the CPP benchmark. Configurations are selected on `dev` before running frozen final settings once on `test`.

## Dataset Splits & Slices

- **Train** (`external/g2pM/data/train.{sent,lb}`): 79,117 rows (retrieval corpus & train-majority statistics).
- **Dev** (`external/g2pM/data/dev.{sent,lb}`): **9,893** queries total:
  - **Hard**: 2,437 queries (target character has ≥10% non-majority readings in train).
  - **Non-majority**: 777 queries (gold reading differs from train-majority reading for that character).
  - **Text-disjoint**: 9,129 queries (raw sentence does not appear in train; identical raw sentences are excluded from retrieval on all queries).
- **Test** (`external/g2pM/data/test.{sent,lb}`): 10,254 queries (2,514 hard, 814 non-majority, 9,499 text-disjoint) — reserved for frozen final comparison.

All accuracy metrics use the repository's normalized pinyin parser (`prediction` in `predictions.jsonl`). Hardware for timed runs: single NVIDIA GeForce RTX 5090.

---

## Dev Set Commands

### 1. Build Normalized Train Vector Caches (79,117 rows)

```bash
# Primary: frozen MacBERT target-character contextual hidden state
.venv/bin/python scripts/build_retrieval_cache.py \
  --model hfl/chinese-macbert-base --pooling target \
  --out data/caches/macbert_target.npz

# Pooling-only control: mean pooling over non-special MacBERT tokens
.venv/bin/python scripts/build_retrieval_cache.py \
  --model hfl/chinese-macbert-base --pooling mean \
  --out data/caches/macbert_mean.npz

# Whole-sentence embedding control: BGE CLS pooling
.venv/bin/python scripts/build_retrieval_cache.py \
  --model BAAI/bge-small-zh-v1.5 --pooling cls \
  --out data/caches/bge_small_cls.npz

# Stretch causal-decoder control: Qwen3-Embedding-0.6B last-token pooling with marked target
.venv/bin/python scripts/build_retrieval_cache.py \
  --model Qwen/Qwen3-Embedding-0.6B --pooling last --mark-target \
  --out data/caches/qwen3_emb_0.6b_last_marked.npz
```

### 2. Standalone Retrieval Evaluation on `dev` (No LLM)

```bash
.venv/bin/python scripts/eval_retrieval.py --split dev --cache data/caches/macbert_target.npz
.venv/bin/python scripts/eval_retrieval.py --split dev --cache data/caches/macbert_mean.npz
.venv/bin/python scripts/eval_retrieval.py --split dev --cache data/caches/bge_small_cls.npz
.venv/bin/python scripts/eval_retrieval.py --split dev --cache data/caches/qwen3_emb_0.6b_last_marked.npz
.venv/bin/python scripts/eval_retrieval.py --split dev --cache data/caches/qwen3_emb_0.6b_last_marked.npz \
  --query-instruction "检索与句中【】内单字用法和普通话读音相同的例句。"
```

### 3. End-to-End `Qwen/Qwen3.5-9B` Evaluation on `dev`

```bash
# Zero-shot baseline
.venv/bin/python scripts/run_eval.py \
  --split dev --out-dir results/qwen3.5-9b_dev_0shot

# Three-shot (fixed train lines 12252, 30, 34962)
.venv/bin/python scripts/run_eval.py \
  --split dev --few-shot --out-dir results/qwen3.5-9b_dev_3shot

# Zero-shot + CC-CEDICT definitions
.venv/bin/python scripts/run_eval.py \
  --split dev --cedict data/cedict.txt.gz \
  --out-dir results/qwen3.5-9b_dev_0shot_cedict

# Three-shot + CC-CEDICT definitions
.venv/bin/python scripts/run_eval.py \
  --split dev --few-shot --cedict data/cedict.txt.gz \
  --out-dir results/qwen3.5-9b_dev_3shot_cedict

# Method 1: Random examples per CC-CEDICT reading (no dict definitions in prompt)
.venv/bin/python scripts/run_eval.py \
  --split dev --cedict data/cedict.txt.gz --no-dict-context \
  --random-examples per-reading --examples-k 5 --seed 42 \
  --out-dir results/qwen3.5-9b_dev_rand_per_reading

# Method 1: CC-CEDICT definitions + random examples per CC-CEDICT reading
.venv/bin/python scripts/run_eval.py \
  --split dev --cedict data/cedict.txt.gz \
  --random-examples per-reading --examples-k 5 --seed 42 \
  --out-dir results/qwen3.5-9b_dev_cedict_rand_per_reading

# Method 2: Frozen MacBERT target-token retrieval (k=5, no dict)
.venv/bin/python scripts/run_eval.py \
  --split dev --semantic-examples \
  --retriever-cache data/caches/macbert_target.npz --examples-k 5 \
  --out-dir results/qwen3.5-9b_dev_macbert_target_k5

# Method 2: CC-CEDICT definitions + frozen MacBERT target-token retrieval (k=5)
.venv/bin/python scripts/run_eval.py \
  --split dev --cedict data/cedict.txt.gz --semantic-examples \
  --retriever-cache data/caches/macbert_target.npz --examples-k 5 \
  --out-dir results/qwen3.5-9b_dev_cedict_macbert_target_k5

# Method 2 (Stretch): CC-CEDICT definitions + Qwen3-Embedding-0.6B last-token retrieval (marked, no instr, k=5)
.venv/bin/python scripts/run_eval.py \
  --split dev --cedict data/cedict.txt.gz --semantic-examples \
  --retriever-cache data/caches/qwen3_emb_0.6b_last_marked.npz --examples-k 5 \
  --out-dir results/qwen3.5-9b_dev_cedict_qwen3_emb_last_marked_k5
```

---

## Method 3 · LoRA fine-tuning on CPP train

Train Qwen3.5-9B on all 79,117 CPP train rows using the base zero-shot instruction and marked sentence. The gold pinyin supplies the target. Run from the repository root with W&B authenticated.

```bash
.venv/bin/python script/train_lora.py --config configs/lora-full.json
```

Trainer’s DataLoader shuffles the training rows each epoch. The same `seed` controls adapter initialization, dropout, and sampling. Keep it at 42 across runs to reproduce each epoch’s order on the same split and device setup.

The full configuration uses one epoch, batch size 16, four accumulation steps, and AdamW weight decay 0.1. The peak learning rate is 0.001 with 5% warmup and cosine decay. LoRA trains 6,946,816 parameters with rank 16, alpha 32, and dropout 0.05. The objective combines supervised cross-entropy with 0.05 × KL(base ‖ adapter). W&B records `train/loss`, `train/answer_ce`, and `train/answer_kl`.

### Dev diagnostic for the first adapter

The first run supervised the pinyin tokens only. It took 60.4 minutes including validation and exported `checkpoint-1237` with dev answer loss 0.03778. This loss measured prediction of the gold pronunciation under teacher forcing. It contained no term for ending the answer. [Training summary](outputs/lora-full/summary.json)

Both greedy evaluations covered the same 9,893 dev rows and used the existing whole-answer parser. The following observations document the stopping issue separately from the final results table.

- **Base zero-shot prompt.** The adapter answered 8,354 correctly (84.44%, +24.20 percentage points over frozen Qwen). Of 1,413 invalid outputs, 1,387 began with the exact gold reading. In 745 cases the only extra content after trimming whitespace was a repetition of the gold tone digit. For example, gold `le5` produced `le555555555555555`. [Evaluation summary](results/qwen3.5-9b_dev_lora_full/summary.json)
- **CC-CEDICT prompt.** The same adapter answered 9,413 correctly (95.15%, +15.01 points over frozen Qwen with CC-CEDICT). Of 299 invalid outputs, 296 began with the gold reading and 237 contained only extra repetitions of its tone digit. Frozen Qwen + CC-CEDICT + MacBERT target top five answered 9,605 correctly (97.09%). On the 777 non-majority rows, the adapter answered 612 correctly (78.76%) and the retrieval run answered 695 (89.45%). [Adapter summary](results/qwen3.5-9b_dev_lora_full_cedict/summary.json) · [Retrieval summary](results/qwen3.5-9b_dev_cedict_macbert_target_k5/summary.json)

The raw text shows generation continuing past a complete reading. The saved predictions omit special tokens and finish reasons, so the exact number of decodes that reached the 16-token cap is unknown. The updated training and validation targets include Qwen’s assistant end-of-turn token (`<|im_end|>`, ID 248046) immediately after each pronunciation. Its prediction contributes to the loss, and newly exported adapters record it as a generation stop token.

### Full run with end-of-turn supervision

One epoch on 79,117 rows produced checkpoint 1,237 in 63.4 minutes including dev validation. Validation cross-entropy was 0.02654 over pronunciation and end-of-turn tokens. The selected adapter is in `outputs/lora-full-eos/best_adapter/`. [Training summary](outputs/lora-full-eos/summary.json)

Across both dev evaluations, all 19,786 generations emitted `<|im_end|>` (ID 248046) and all parsed as one reading. Each prediction records its first generated stop-token ID before decoding strips special tokens. Zero rows exhausted the 16-token budget without a stop. The earlier full adapter produced 1,413 invalid answers with the base prompt and 299 with CC-CEDICT. [Base dev summary](results/qwen3.5-9b_dev_lora_full_eos/summary.json) · [CC-CEDICT dev summary](results/qwen3.5-9b_dev_lora_full_eos_cedict/summary.json)

The two dev evaluations used these commands:

```bash
.venv/bin/python scripts/run_eval.py --split dev \
  --adapter outputs/lora-full-eos/best_adapter \
  --out-dir results/qwen3.5-9b_dev_lora_full_eos

.venv/bin/python scripts/run_eval.py --split dev \
  --adapter outputs/lora-full-eos/best_adapter --cedict data/cedict.txt.gz \
  --out-dir results/qwen3.5-9b_dev_lora_full_eos_cedict
```

### Prompt-alignment control: LoRA trained on `0-shot + CC-CEDICT`

To test whether the accuracy drop from `LoRA (base-trained) + base` (`98.57%` dev, `98.54%` test) to `LoRA (base-trained) + CC-CEDICT` (`98.31%` dev and test) reflected prompt overfitting rather than dictionary interference, we trained a second adapter (`configs/lora-full-cedict.json`) with the exact same hyperparameters (`r=16`, `alpha=32`, `lr=1e-3`, `kl=0.05`, 1 epoch, `seed=42`) on the `0-shot + CC-CEDICT` `<RAG>` prompt. One epoch over 79,117 rows (`11,857,147` input tokens) completed in 142.0 minutes (`checkpoint-1237`) with validation cross-entropy **0.01492** (nearly half the base-trained adapter's `0.02654`). [Training summary](outputs/lora-full-eos-cedict/summary.json)

```bash
.venv/bin/python script/train_lora.py --config configs/lora-full-cedict.json

# Dev & test 2x2 prompt-alignment evaluations
.venv/bin/python scripts/run_eval.py --split dev --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --adapter outputs/lora-full-eos-cedict/best_adapter --batch-size 32 \
  --out-dir results/qwen3.5-9b_dev_lora_cedict_eos_base
.venv/bin/python scripts/run_eval.py --split dev --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --adapter outputs/lora-full-eos-cedict/best_adapter --cedict data/cedict.txt.gz --batch-size 32 \
  --out-dir results/qwen3.5-9b_dev_lora_cedict_eos_cedict
.venv/bin/python scripts/run_eval.py --split test --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --adapter outputs/lora-full-eos-cedict/best_adapter --batch-size 32 \
  --out-dir results/qwen3.5-9b_test_lora_cedict_eos_base
.venv/bin/python scripts/run_eval.py --split test --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --adapter outputs/lora-full-eos-cedict/best_adapter --cedict data/cedict.txt.gz --batch-size 32 \
  --out-dir results/qwen3.5-9b_test_lora_cedict_eos_cedict
```

| Train Prompt | Eval Prompt | Dev Overall / Hard / Non-maj (Invalid) | Test Overall / Hard / Non-maj (Invalid) |
|---|---|---|---|
| Base zero-shot (`lora-full-eos`) | **Base zero-shot** *(matched)* | **98.57%** / 96.72% / 85.97% (0.00%) | **98.54%** / 95.78% / 85.63% (0.00%) |
| Base zero-shot (`lora-full-eos`) | CC-CEDICT *(mismatched)* | 98.31% / 95.77% / 84.94% (0.00%) | 98.31% / 95.07% / 84.52% (0.00%) |
| CC-CEDICT (`lora-full-eos-cedict`) | **CC-CEDICT** *(matched)* | **98.78%** / **96.88%** / **89.96%** (0.00%) | **98.71%** / **96.42%** / **90.29%** (0.00%) |
| CC-CEDICT (`lora-full-eos-cedict`) | Base zero-shot *(mismatched)* | 16.32% / 14.36% / 14.03% (**68.89%**) | 16.30% / 13.40% / 12.78% (**69.32%**) |

**Diagnosis:** The 2×2 matrix strongly confirms prompt overfitting. When trained *with* CC-CEDICT, LoRA achieves the best accuracy of any method on every slice—**98.78%** dev (`89.96%` non-majority, +3.99 pp over base-LoRA) and **98.71%** test (`90.29%` non-majority, +4.66 pp over base-LoRA and +1.84 pp over MacBERT top-5 RAG)—with zero invalid outputs. Conversely, removing the `<RAG>` block at test time causes a catastrophic collapse to **16.32%** dev / **16.30%** test (`68.89%` / `69.32%` invalid): every row still terminates cleanly at `<|im_end|>`, but **96.4%** of invalid dev outputs (`6,568/6,815`; **96.2%** / `6,836/7,108` on test) are bare toneless syllables (e.g., `le`, `shi`, `ji`), and **74.9%** (`5,105` dev; **74.6%** / `5,302` test) match the exact gold syllable. Thus, the CC-CEDICT-trained LoRA learned to rely on the `<RAG>` candidate list for tone-digit selection and skips the tone digit before `<|im_end|>` when `<RAG>` is omitted.

---

## Method 4 · Candidate-Constrained Scoring & One-Step JitRL

Score each character's candidate set (`CC-CEDICT ∪ observed CPP train readings`, 1–5 readings per character) by summed token log-probability including Qwen's assistant end-of-turn token (`<|im_end|>`, matching LoRA's answer boundary), then apply full-bucket similarity-weighted memory votes $\widehat Q_a = \sum_i w_i \mathbf{1}[y_i=a] / \sum_i w_i$ with $w_i = \exp(s_i / \tau)$ and $p(a) = \operatorname{softmax}_a(z_a + \beta \widehat Q_a)$ using frozen `data/caches/macbert_target.npz`. Identical raw sentences are excluded from every bucket.

Hyperparameters ($\tau$, $\beta$) are stored in versioned JSON configs under `configs/`. A 100-setting grid sweep on `pilot` ($n=500$, `configs/jitrl-pilot-sweep.json`) selected $\tau = 0.02, \beta = 6.0$ for similarity-weighted JitRL (`98.20%` overall, `96.40%` hard, `95.65%` non-majority vs `82.20%` at $\beta=0$ and `97.40%` for memory-vote-alone at $\tau=0.02$) and $\beta = 4.0$ for the uniform train-frequency control (`91.40%` overall).

```bash
# Stage 1: Dictionary-only, candidate-constrained Qwen control (beta = 0) on dev
.venv/bin/python scripts/run_eval.py \
  --split dev --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --cedict data/cedict.txt.gz --candidate-scoring --batch-size 32 \
  --out-dir results/qwen3.5-9b_dev_0shot_cedict_candidates

# Stage 2: One-step JitRL and Core controls on dev (pilot-selected hyperparameters)
.venv/bin/python scripts/run_jitrl.py --config configs/jitrl-dev-macbert-target.json
.venv/bin/python scripts/run_jitrl.py --config configs/jitrl-dev-uniform.json
.venv/bin/python scripts/run_jitrl.py --config configs/jitrl-dev-memory-only-macbert-target.json
.venv/bin/python scripts/run_jitrl.py --config configs/jitrl-dev-memory-only-uniform.json

# No-dict-context ablation (base zero-shot prompt for Qwen z_a, same candidate set & tau=0.02, beta=6.0)
.venv/bin/python scripts/run_eval.py \
  --split dev --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --cedict data/cedict.txt.gz --no-dict-context --candidate-scoring --batch-size 32 \
  --out-dir results/qwen3.5-9b_dev_0shot_candidates
.venv/bin/python scripts/run_jitrl.py --config configs/jitrl-dev-macbert-target-nodict.json
```

**Dev candidate coverage & tone-error audit** (`results/qwen3.5-9b_dev_0shot_cedict_candidates/summary.json`): `CC-CEDICT ∪ train` covers **9,893/9,893 (100.00%)** of `dev` gold labels (mean 2.15 candidates/query, median 2, max 5, 205 single-candidate rows; all 9,893 queries have non-empty eligible train buckets, median 160 rows). Of 1,700 errors made by candidate-constrained Qwen ($\beta=0$), **1,097** (64.5%) are tone-only errors, giving a tone-correction ceiling of **93.90%** overall (90.07% hard, 82.37% non-majority).

---

## Method 5 · Token-Level JitRL (Stretch)

Apply similarity-weighted memory adjustment at **each decoding step** over a canonical BPE token-ID trie (including `<|im_end|>`) using frozen `data/caches/macbert_target.npz` weights $w_i = \operatorname{softmax}(s_i/\tau)$, damped Bellman max-backup $\widehat Q(u \mid x, p) = \max_{a \in \mathcal{C}(x, p, u)} W_{\text{leaf}}(a) / (\epsilon + M(p))$ (`epsilon = 0.05`), and next-token score $s_t(u) = \ell_t^{\text{vocab}}(u) + \beta_{\text{eff}} \widehat Q(u \mid x, p)$. Supports both **trie-constrained** (`constrain_to_trie=true`, greedy $B=1$ or exact trie beam $B=5$) and **unconstrained full-vocabulary** (`constrain_to_trie=false`, decoded-string trie synchronization over all 248,064 tokens) decoding with single-prefill KV caching.

**Pilot hyperparameter check (`n = 500`):** Stage-1 per-token candidate scoring on `pilot` matched `82.20%` (`411/500`, `38.1s`). The pilot sweep (`configs/token-jitrl-pilot-sweep.json`) selected $(\tau=0.02, \beta=6.0, \epsilon=0.0)$ for `token_jitrl_greedy_max` (`98.20%` overall, `96.40%` hard, `95.65%` non-majority, `98.06%` text-disjoint) and $(\tau=0.02, \beta=6.0, \epsilon=0.05)$ for `token_jitrl_beam_max` (tied at `98.20%`), matching Method 4's $(\tau=0.02, \beta=6.0)$. We retain $(\tau=0.02, \beta=6.0, \epsilon=0.05)$ as the primary matched setting on `dev` and report all sweep arms below.

```bash
# Pilot sanity & hyperparameter check (n = 500)
.venv/bin/python scripts/run_eval.py \
  --split pilot --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --cedict data/cedict.txt.gz --candidate-scoring --batch-size 32 \
  --out-dir results/qwen3.5-9b_pilot_0shot_cedict_token_candidates
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-pilot-sweep.json --sweep

# Dev Stage-1 per-token candidate scoring (verifies beta=0 complete-reading = 82.82%)
.venv/bin/python scripts/run_eval.py \
  --split dev --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --cedict data/cedict.txt.gz --candidate-scoring --batch-size 32 \
  --out-dir results/qwen3.5-9b_dev_0shot_cedict_token_candidates

# Dev offline constrained evaluations & full ablation sweep
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-dev-macbert-target.json
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-dev-tone-only.json
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-dev-sweep.json --sweep

# Dev online single-prefill KV-cached runs (constrained, unconstrained union, unconstrained train_only)
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-dev-macbert-target-online.json
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-dev-macbert-target-unconstrained.json
.venv/bin/python scripts/run_token_jitrl.py --config configs/token-jitrl-dev-macbert-target-unconstrained-train-only.json
```

### Method 5 Ablation Ladder on `dev` (`n = 9,893`)

| Variant | Overall | Hard (n=2,437) | Non-majority (n=777) | Text-disjoint (n=9,129) | Invalid | Mean Prompt Tokens | Inference Time | Output Directory |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Constrained greedy ($\beta=0$, `beta_zero_greedy`) | 82.96% (8,207) | 72.71% | 62.81% | 83.37% | 0.00% | 146.5 | 443.1s *(Stage-1)* | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |
| Constrained beam $B=5$ ($\beta=0$, `beta_zero_beam`) | 82.82% (8,193) | 73.20% | 63.06% | 83.23% | 0.00% | 146.5 | 443.1s *(Stage-1)* | `results/qwen3.5-9b_dev_0shot_cedict_token_candidates` |
| Memory-only trie (`uniform`, no LLM) | 92.12% (9,113) | 72.59% | 0.13% | 92.30% | 0.00% | — | 0.2s | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |
| Memory-only trie (`macbert_target`, $\tau=0.02$, no LLM) | 98.28% (9,723) | 95.40% | 85.20% | 98.37% | 0.00% | — | 2.9s | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |
| Token JitRL `tone_only` ($\tau=0.02, \beta=6.0, \epsilon=0.05$) | 92.80% (9,181) | 86.95% | 74.13% | 93.16% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_tone_only` |
| Token JitRL `tone_only` *(dev-sweep best: $\beta=4.0, \epsilon=0$)* | 92.84% (9,185) | 87.03% | 74.52% | 93.21% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |
| Token JitRL `uniform` *(dev-sweep best: $\beta=6.0, \epsilon=0$)* | 93.45% (9,245) | 78.38% | 30.24% | 93.54% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |
| Token JitRL constrained greedy `max` / `sum` ($\tau=0.02, \beta=6.0, \epsilon=0.05$, offline) | 98.30% (9,725) | 95.69% | 85.97% | 98.37% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_macbert_target` |
| Token JitRL constrained beam $B=5$ `max` / `sum` ($\tau=0.02, \beta=6.0, \epsilon=0.05$) | 98.30% (9,725) | 95.73% | 85.84% | 98.36% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |
| **Token JitRL constrained greedy `max` (online KV-cached)** | **98.30% (9,725)** | **95.69%** | **85.97%** | **98.37%** | **0.00%** | **146.5** | **236.3s** *(233.3s LLM)* | `results/qwen3.5-9b_dev_token_jitrl_macbert_target_online` |
| **Token JitRL unconstrained full-vocab (`cedict_union_train`, online KV)** | **98.30% (9,725)** | **95.69%** | **85.97%** | **98.37%** | **0.00%** | **146.5** | **234.9s** *(232.0s LLM)* | `results/qwen3.5-9b_dev_token_jitrl_macbert_target_unconstrained` |
| **Token JitRL unconstrained full-vocab (`train_only`, online KV)** | **98.30% (9,725)** | **95.69%** | **85.97%** | **98.37%** | **0.00%** | **146.5** | **237.7s** *(234.7s LLM)* | `results/qwen3.5-9b_dev_token_jitrl_macbert_target_unconstrained_train_only` |
| Token JitRL constrained greedy *(dev-sweep best: $\tau=0.02, \beta=10, \epsilon=0.1$)* | 98.36% (9,731) | 95.65% | 85.84% | 98.46% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target/best` |
| Token JitRL constrained beam $B=5$ *(dev-sweep best: $\tau=0.02, \beta=15, \epsilon=0.05$)* | 98.38% (9,733) | 95.81% | 85.84% | 98.48% | 0.00% | 146.5 | 446.5s *(offline)* | `results/qwen3.5-9b_dev_token_jitrl_sweep_macbert_target` |

**Key Method 5 Diagnostics (`predictions.jsonl` & `step_trace`):**
- **Exact online parity & 1.85× speedup:** Online KV-cached constrained greedy (`236.3s` total = `233.3s` Qwen + `2.9s` retrieval/Q) had **0/9,893 prediction disagreements** with offline decoding (`446.5s`), running **1.85× faster** than Method 4 (`437.7s`) and matching `LoRA + CC-CEDICT` (`230.7s`).
- **Baselines comparison:** At the matched pilot-selected setting ($\tau=0.02, \beta=6.0, \epsilon=0.05$), Token-Level JitRL (`98.30%`, `9,725/9,893`) beats free generation `Qwen 0-shot + CC-CEDICT` (`80.14%`) by **+18.16 pp**, candidate-constrained $\beta=0$ (`82.82%`) by **+15.48 pp**, and Method 4 One-Step JitRL (`98.29%`) by +1 query (**5 disagreements**: Token JitRL wins 3 vs. 2 on `番`, `吓`, `晕` vs. `乐`, `陂`), while essentially tying `LoRA + CC-CEDICT` (`98.31%`; **203 disagreements**, 101 vs. 102) and beating it by **+1.03 pp** on `non-majority` (`85.97%` vs. `84.94%`).
- **Bellman `max` vs. `sum` & Greedy ($B=1$) vs. Exact Trie Beam ($B=5$):** At $(\tau=0.02, \beta=6.0, \epsilon=0.05)$, `max` and `sum` had **0/9,893 disagreements** for both $B=1$ and $B=5$; across the full 144-setting `dev` sweep they diverged on 14 settings (primarily softer $\tau \in \{0.05, 0.1\}$ where `max` consistently won at higher $\beta$, e.g. +2 queries at $\tau=0.1, \beta=15$). Greedy ($B=1$) vs. exact trie beam ($B=5$) disagreed on **6/9,893 queries** at $(\tau=0.02, \beta=6.0, \epsilon=0.05)$ (3–3 tie overall: `柏`/`薄`/`缪` for $B=5$ vs. `圈`/`恶`/`吓` for $B=1$; at $\beta=0$ they disagreed on 142 queries, 74–60–8 in favor of greedy). Crucially, $\epsilon=0.05$ denominator shrinkage protected beam search from sparse-prefix outlier blow-up: at $(\tau=0.02, \beta=6.0)$, $B=5$ dropped from `98.30%` (`9,725`) at $\epsilon=0.05$ to `98.18%` (`9,713`, **−12 queries**) at $\epsilon=0.0$.
- **Tone-only ablation vs. `93.90%` tone-correction ceiling:** Restricting $+\beta \widehat Q_t$ to pure tone-branching steps (`mode="tone_only"`, $\tau=0.02, \beta=6.0, \epsilon=0.05$) reached **92.80%** (`9,181/9,893`, `86.95%` hard, `74.13%` non-majority; `92.84%` at $\beta=4.0$)—capturing nearly all of the `93.90%` complete-reading tone-correction ceiling (`93.70%` greedy-syllable ceiling) by fixing **1,022** tone errors over `beta_zero_greedy` (48 regressions, net +974) and cutting tone-only errors from `1,097` to `89`.
- **Unconstrained (`constrain_to_trie=false`) trace audit:** With `cedict_union_train`, full-vocabulary Token-Level JitRL (`234.9s`) had **0/9,893 disagreements** with constrained greedy, **0 invalid outputs**, **0 off-trie detours**, and **0 out-of-candidate predictions**—confirming that soft $+\beta \widehat Q_t$ logit modulation alone drives the accuracy gain without hard vocabulary masking. With `train_only` (`9,882/9,893 = 99.89%` candidate coverage; 11 `dev` queries missing their gold reading in `train`), Qwen took **9 off-trie step-0 exits** (8 `陂` $\to$ `pi2`, 1 `浜` $\to$ `bang1`; 0 re-matches, 0 invalid outputs) where its logit margin exceeded $+5.71$, producing identical predictions to `cedict_union_train` because those readings were already in CC-CEDICT. On the **11 `dev` queries** whose gold reading is absent from `train`, both `train_only` and `cedict_union_train` scored **0/11** (vs. `8/11` for free 0-shot) because every character's eligible train bucket placed 100% weight on another observed reading (usually same syllable, different tone), overriding Qwen's unboosted gold preference at $\beta=6.0$.

---

## Dev Results

### 1. Train Vector Cache Build Summary

| Cache Path | Model | Pooling | Dim | Train Encode Time |
|---|---|---|---:|---:|
| `data/caches/macbert_target.npz` | `hfl/chinese-macbert-base` | `target` | 768 | 12.90s *(vectorized; 15.78s initial)* |
| `data/caches/macbert_mean.npz` | `hfl/chinese-macbert-base` | `mean` | 768 | 12.53s |
| `data/caches/bge_small_cls.npz` | `BAAI/bge-small-zh-v1.5` | `cls` | 512 | 3.26s |
| `data/caches/qwen3_emb_0.6b_last_marked.npz` | `Qwen/Qwen3-Embedding-0.6B` | `last` *(marked)* | 1024 | 36.79s |

### 2. Standalone Exact-Character Bucket Retrieval on `dev` (`n = 9,893`)

| Encoder + Pooling | Overall hit@1 | Overall hit@5 | Overall hit@20 | Overall MRR | Hard hit@1 | Non-maj hit@1 | Non-maj hit@5 | Non-maj hit@20 | Text-disjoint hit@1 | Query Enc + Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MacBERT (`target`)** | **98.15%** (9,710) | **99.48%** (9,842) | **99.81%** (9,874) | **0.9876** | **94.99%** | **85.46%** (664/777) | **94.08%** (731/777) | **97.55%** (758/777) | **98.24%** | 2.27s + 0.58s |
| Qwen3-Embedding-0.6B (`last`, marked, no instr) | 95.99% (9,496) | 99.18% (9,812) | 99.71% (9,864) | 0.9739 | 88.47% | 72.84% (566/777) | 90.60% (704/777) | 96.27% (748/777) | 96.09% | 5.56s + 0.51s |
| Qwen3-Embedding-0.6B (`last`, marked + Chinese instr) | 95.26% (9,424) | 98.92% (9,786) | 99.73% (9,866) | 0.9691 | 85.31% | 66.92% (520/777) | 87.39% (679/777) | 96.53% (750/777) | 95.31% | 8.37s + 0.51s |
| BGE-small (`cls`) | 95.94% (9,491) | 99.17% (9,811) | 99.74% (9,867) | 0.9738 | 88.06% | 72.20% (561/777) | 90.99% (707/777) | 96.65% (751/777) | 96.05% | 0.85s + 0.47s |
| MacBERT (`mean`) | 95.83% (9,480) | 99.03% (9,797) | 99.68% (9,861) | 0.9729 | 88.26% | 71.69% (557/777) | 88.93% (691/777) | 96.01% (746/777) | 95.93% | 2.21s + 0.50s |

### 3. End-to-End `Qwen/Qwen3.5-9B` Comparison on `dev` (`n = 9,893`)

| Method | Overall | Hard (n=2,437) | Non-majority (n=777) | Text-disjoint (n=9,129) | Invalid | Mean Prompt Tokens | Inference Time | Output Directory |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Train-majority baseline | 92.15% | 72.71% | 0.00% | 92.29% | 0.00% | — | — | — |
| Memory vote alone (`uniform`, eligible bucket, no LLM) | 92.12% | 72.59% | 0.13% | 92.30% | 0.00% | — | 0.2s | `results/qwen3.5-9b_dev_memory_only_uniform` |
| MacBERT `target` 1-NN *(no LLM)* | 98.15% | 94.99% | 85.46% | 98.24% | 0.00% | — | 2.8s *(enc+rank)* | `data/caches/macbert_target.npz` |
| Memory vote alone (`macbert_target`, $\tau=0.02$, no LLM) | 98.28% | 95.40% | 85.20% | 98.37% | 0.00% | — | 2.9s *(enc+rank+vote)* | `results/qwen3.5-9b_dev_memory_only_macbert_target` |
| Qwen 0-shot | 60.24% | 49.57% | 42.34% | 60.59% | 7.51% | — | — | `results/qwen3.5-9b_dev_0shot` |
| Qwen 0-shot *(candidate-scored, no dict, $\beta=0$)* | 79.96% | 64.10% | 52.51% | 80.19% | 0.00% | 78.5 | 224.4s | `results/qwen3.5-9b_dev_0shot_candidates` |
| Qwen 3-shot (train) | 72.39% | 59.54% | 46.07% | 72.76% | 0.00% | — | — | `results/qwen3.5-9b_dev_3shot` |
| Qwen 0-shot + CC-CEDICT | 80.14% | 69.43% | 59.20% | 80.43% | 0.08% | — | — | `results/qwen3.5-9b_dev_0shot_cedict` |
| Qwen 0-shot + CC-CEDICT *(candidate-scored, $\beta=0$)* | 82.82% | 73.20% | 63.06% | 83.23% | 0.00% | 146.5 | 434.8s | `results/qwen3.5-9b_dev_0shot_cedict_candidates` |
| Qwen 3-shot + CC-CEDICT | 79.66% | 67.34% | 55.98% | 79.81% | 0.02% | — | — | `results/qwen3.5-9b_dev_3shot_cedict` |
| Qwen + random per-reading (`k=5`, no dict, avg 7.1 ex) | 87.46% | 83.38% | 81.98% | 87.46% | 0.19% | 328.8 | 516.9s | `results/qwen3.5-9b_dev_rand_per_reading` |
| Qwen + CC-CEDICT + random per-reading (`k=5`, avg 7.1 ex) | 91.78% | 88.59% | 89.45% | 91.80% | 0.03% | 388.0 | 579.3s | `results/qwen3.5-9b_dev_cedict_rand_per_reading` |
| One-step JitRL (`uniform`, + CC-CEDICT, $\beta=4.0$) | 93.43% | 78.54% | 37.07% | 93.56% | 0.00% | 146.5 | 435.0s | `results/qwen3.5-9b_dev_jitrl_uniform` |
| Qwen + MacBERT `target` (`k=5`, no dict, 5 ex) | 95.81% | 92.29% | 83.53% | 95.83% | 0.07% | 257.6 | 422.6s | `results/qwen3.5-9b_dev_macbert_target_k5` |
| Qwen + CC-CEDICT + Qwen3-Embedding-0.6B (`last`, marked, no instr, `k=5`, 5 ex) | 96.09% | 93.15% | 89.45% | 96.09% | 0.01% | 308.5 | 476.6s | `results/qwen3.5-9b_dev_cedict_qwen3_emb_last_marked_k5` |
| Qwen + CC-CEDICT + MacBERT `target` (`k=5`, 5 ex) | 97.09% | 94.34% | 89.45% | 97.16% | 0.01% | 316.6 | 459.1s | `results/qwen3.5-9b_dev_cedict_macbert_target_k5` |
| One-step JitRL (`macbert_target`, no dict, $\tau=0.02, \beta=6.0$) | 97.65% | 94.01% | 81.60% | 97.81% | 0.00% | 78.5 | 227.5s | `results/qwen3.5-9b_dev_jitrl_macbert_target_nodict` |
| One-step JitRL (`macbert_target`, + CC-CEDICT, $\tau=0.02, \beta=6.0$) | 98.29% | 95.61% | 85.71% | 98.38% | 0.00% | 146.5 | 437.7s | `results/qwen3.5-9b_dev_jitrl_macbert_target` |
| Token-Level JitRL constrained greedy (`macbert_target`, + CC-CEDICT, online KV, $\tau=0.02, \beta=6.0, \epsilon=0.05$) | 98.30% | 95.69% | 85.97% | 98.37% | 0.00% | 146.5 | 236.3s | `results/qwen3.5-9b_dev_token_jitrl_macbert_target_online` |
| Token-Level JitRL unconstrained full-vocab (`macbert_target`, + CC-CEDICT, online KV, $\tau=0.02, \beta=6.0, \epsilon=0.05$) | 98.30% | 95.69% | 85.97% | 98.37% | 0.00% | 146.5 | 234.9s | `results/qwen3.5-9b_dev_token_jitrl_macbert_target_unconstrained` |
| Token-Level JitRL unconstrained `train_only` (`macbert_target`, + CC-CEDICT, online KV, $\tau=0.02, \beta=6.0, \epsilon=0.05$) | 98.30% | 95.69% | 85.97% | 98.37% | 0.00% | 146.5 | 237.7s | `results/qwen3.5-9b_dev_token_jitrl_macbert_target_unconstrained_train_only` |
| Token-Level JitRL `tone_only` ablation (`macbert_target`, + CC-CEDICT, $\tau=0.02, \beta=6.0, \epsilon=0.05$) | 92.80% | 86.95% | 74.13% | 93.16% | 0.00% | 146.5 | 446.5s | `results/qwen3.5-9b_dev_token_jitrl_tone_only` |
| LoRA (base-trained) + base zero-shot prompt | 98.57% | 96.72% | 85.97% | 98.63% | 0.00% | 78.5 | 165.0s | `results/qwen3.5-9b_dev_lora_full_eos` |
| LoRA (base-trained) + CC-CEDICT | 98.31% | 95.77% | 84.94% | 98.41% | 0.00% | 146.5 | 230.7s | `results/qwen3.5-9b_dev_lora_full_eos_cedict` |
| LoRA (CC-CEDICT-trained) + base zero-shot prompt *(mismatched)* | 16.32% | 14.36% | 14.03% | 15.98% | 68.89% | 78.5 | 136.9s | `results/qwen3.5-9b_dev_lora_cedict_eos_base` |
| **LoRA (CC-CEDICT-trained) + CC-CEDICT** | **98.78%** | **96.88%** | **89.96%** | **98.78%** | **0.00%** | **146.5** | **248.5s** | `results/qwen3.5-9b_dev_lora_cedict_eos_cedict` |

---

## Analysis & Key Findings (`dev`)

**Full LoRA achieved the highest overall dev accuracy with the base zero-shot prompt:** 9,752/9,893 (98.57%), up from 60.24% for frozen Qwen. Adding CC-CEDICT brought LoRA to 9,726/9,893 (98.31%): the dictionary fixed 13 answers and changed 39 correct answers to errors. With CC-CEDICT, LoRA scored 121 more correct overall than frozen Qwen + CC-CEDICT + MacBERT top five (98.31% versus 97.09%). On the non-majority slice the retrieval method retained the advantage, with 695/777 correct (89.45%) versus 660/777 (84.94%) for LoRA + CC-CEDICT.

1. **Target-token pooling decisively outperforms whole-sentence embeddings — including a 6× larger causal-decoder embedder.**
   Holding the encoder completely fixed (`hfl/chinese-macbert-base`), reading out the target character's contextual hidden state (`target`) beats mean pooling (`mean`) by **+2.32 pp** overall `hit@1`, **+6.73 pp** on `hard` `hit@1`, and **+13.77 pp** on `non-majority` `hit@1` (**85.46%** vs **71.69%**) — and **+5.15 pp** on `non-majority` `hit@5` (**94.08%** vs **88.93%**). It similarly outperforms both `BAAI/bge-small-zh-v1.5` (`cls`, **+13.26 pp** non-majority `hit@1`) and `Qwen/Qwen3-Embedding-0.6B` (`last` with marked target, **+12.62 pp** non-majority `hit@1`, **+3.48 pp** non-majority `hit@5`). End-to-end with `Qwen/Qwen3.5-9B` + CC-CEDICT at the same 5-example budget, MacBERT `target` still beats `Qwen3-Embedding-0.6B` by **+1.00 pp** overall (**97.09%** vs **96.09%**, +99 queries), **+1.19 pp** on `hard` (**94.34%** vs **93.15%**), and **+1.07 pp** on `text-disjoint` (**97.16%** vs **96.09%**) while encoding queries 2.4× faster (2.27s vs 5.56s). Adding a Chinese query instruction (`指令：...\n句子：`) to `Qwen3-Embedding-0.6B` degraded retrieval (`72.84%` → `66.92%` non-majority `hit@1`), likely due to asymmetric query/passage mismatch and template divergence from Qwen3-Embedding's English `Instruct: ...\nQuery:` pretraining format.
2. **Semantic retrieval outperforms random per-reading examples despite a smaller example budget.**
   `Qwen + CC-CEDICT + MacBERT target (k=5)` reaches **97.09%** overall (**+5.31 pp** over `CC-CEDICT + random per-reading`'s 91.78% and **+4.94 pp** over the 92.15% train-majority baseline) and **94.34%** on `hard` (**+5.75 pp**). Without CC-CEDICT, MacBERT `target` improves overall accuracy by **+8.35 pp** over no-dict random per-reading (95.81% vs 87.46%). Note that `random per-reading` samples up to 5 examples *per CC-CEDICT reading* (mean 7.13 examples, up to 15), whereas semantic retrieval uses a fixed 5-example total budget—so the shorter prompts (316.6 vs 388.0 mean tokens) and lower LLM inference time (459.1s vs 579.3s) are a direct result of the smaller example budget rather than an apples-to-apples latency gain. Isolating the effect of ranking at an equal 5-example budget requires the pending `--random-examples same-char --examples-k 5` control (where semantic retrieval adds ~2.8s of query encoding + ranking overhead).
3. **CC-CEDICT definitions remain strongly complementary to top-5 semantic examples.**
   Adding CC-CEDICT on top of `MacBERT target (k=5)` gains **+1.28 pp** overall (97.09% vs 95.81%), **+2.05 pp** on `hard` (94.34% vs 92.29%), and **+5.92 pp** on `non-majority` (89.45% vs 83.53%), while reducing invalid outputs from 7 to 1. Because top-5 cosine neighbors for a minority usage still frequently include majority-reading sentences (or miss the gold reading on 5.9% of non-majority queries), CC-CEDICT definitions keep the minority reading and its glosses visible in the prompt.
4. **LLM contextual reasoning vs. pure nearest-neighbor memory.**
   On `non-majority` readings, `Qwen + CC-CEDICT + MacBERT target (k=5)` outperforms pure MacBERT `target` 1-NN by **+3.99 pp** (**89.45%** vs **85.46%**), confirming that Qwen uses the retrieved sentences and dictionary glosses for genuine contextual disambiguation rather than blindly copying the top neighbor. Conversely, pure MacBERT 1-NN is still slightly higher overall (**98.15%** vs **97.09%**) and on `hard` (**94.99%** vs **94.34%**) because it rarely flips majority readings incorrectly. This complementarity directly motivates **Method 4 (one-step JitRL)**, which combines Qwen's candidate log-probabilities with similarity-weighted memory votes over the full character bucket.
5. **Shortlist sizing for Stretch Method 6 (reranker).**
   MacBERT `target` reaches **99.81%** overall `hit@20` (99.84% `hard`, 97.55% `non-majority`), confirming a top-20 shortlist captures almost all recoverable gold readings.
6. **Candidate-constrained scoring and one-step JitRL (Method 4) match LoRA + CC-CEDICT with frozen weights.**
   Scoring `CC-CEDICT ∪ train` candidates with summed token log-probability including `<|im_end|>` ($\beta=0$) improves frozen Qwen + CC-CEDICT by **+2.68 pp** overall (`82.82%` vs `80.14%`), **+3.77 pp** on `hard` (`73.20%` vs `69.43%`), and **+3.86 pp** on `non-majority` (`63.06%` vs `59.20%`) with zero invalid outputs. Adding uniform train-frequency adjustment (`jitrl_uniform`, $\beta=4.0$) raises overall accuracy to **93.43%** (+10.61 pp over $\beta=0$, +1.28 pp over train-majority) but drops non-majority accuracy to `37.07%`. Replacing uniform weights with full-bucket MacBERT target-similarity weights (`jitrl_similarity`, pilot-selected $\tau=0.02, \beta=6.0$) jumps to **98.29%** overall (`9,724/9,893`), **95.61%** `hard`, **85.71%** `non-majority`, and **98.38%** `text-disjoint`—beating MacBERT top-5 RAG by **+1.20 pp** overall (+119 queries) at less than half the prompt length (146.5 vs 316.6 mean tokens) and matching LoRA + CC-CEDICT (`98.31%`, 2 queries apart) while outperforming it on `non-majority` (`85.71%` vs `84.94%`). Compared to the matched similarity memory-vote-alone control at $\tau=0.02$ (`98.28%` overall, `95.40%` hard, `85.20%` non-majority), JitRL and memory-vote-alone disagree on 61/9,893 queries, with JitRL winning 31 vs 30 overall (+5 net on `hard`, +4 net on `non-majority`, 18 vs 14). Dropping CC-CEDICT definitions from Qwen's prompt while keeping the same candidate set and $(\tau=0.02, \beta=6.0)$ reduces candidate-scored $\beta=0$ accuracy from `82.82%` to `79.96%` (`64.10%` hard, `52.51%` non-majority) and lowers JitRL from `98.29%` to **97.65%** (`94.01%` hard, `81.60%` non-majority, `97.81%` text-disjoint, 227.5s, 78.5 mean prompt tokens)—confirming that CC-CEDICT definitions meaningfully improve Qwen's base log-probabilities for JitRL (+0.64 pp overall, +1.60 pp hard, +4.12 pp non-majority), while no-dict JitRL still beats no-dict MacBERT top-5 RAG (`95.81%`) by +1.84 pp in roughly half the latency.
7. **Token-Level JitRL (Method 5 · Stretch) matches Method 4 and LoRA + CC-CEDICT in 1.85× less latency—even without hard vocabulary masking.**
   Online KV-cached Token-Level JitRL ($\tau=0.02, \beta=6.0, \epsilon=0.05$) achieves **98.30%** (`9,725/9,893`) overall, **95.69%** `hard`, **85.97%** `non-majority`, and **98.37%** `text-disjoint` with **0.00%** invalid outputs in **236.3s** (constrained) and **234.9s** (unconstrained full-vocabulary over all 248k tokens)—cutting latency by **1.85×** vs. Method 4 (`437.7s`) and matching `LoRA + CC-CEDICT` (`230.7s`, `98.31%`) while beating it by +1.03 pp on `non-majority`. Removing hard trie masking (`constrain_to_trie=false`) produces **0/9,893 disagreements** and **0 off-trie detours** on `cedict_union_train`, confirming soft $+\beta \widehat Q_t$ logit modulation carries the full gain. The `tone_only` ablation reaches **92.80%** (vs. the `93.90%` tone-correction ceiling), and $\epsilon=0.05$ shrinkage prevents sparse-prefix outlier blow-up under exact trie beam search (+12 queries over $\epsilon=0.0$ at $\tau=0.02, \beta=6.0$; `98.38%` dev-sweep peak at $B=5, \beta=15$).

---

## Pending `dev` Checks Before Freezing for `test`

- [x] Dictionary-only, candidate-constrained Qwen control (`dev`) + candidate coverage & tone-error audit
- [ ] Method 1 five-total random control (`--random-examples same-char --examples-k 5`) on `dev`
- [ ] Method 2 end-to-end `dev` controls with `macbert_mean.npz` and `bge_small_cls.npz` *(Stretch `Qwen/Qwen3-Embedding-0.6B` completed above)*
- [x] Method 3 LoRA with end-of-turn supervision trained and evaluated on dev with both prompts
- [x] Method 4 one-step JitRL + uniform & memory-vote-alone controls on `dev` *(evaluated with pilot-selected $\tau=0.02, \beta=6.0$; full `dev` sweep optional using cached `option_logits`)*
- [x] Method 5 (Stretch) Token-Level JitRL evaluation, offline ablation ladder, tone-only check, and online KV-cached constrained/unconstrained runs on `dev`
- [ ] Second model family + smaller Qwen comparison on `dev`

---

## Final `test` Split Comparison (`n = 10,254`)

All frozen configurations below use pinned `Qwen/Qwen3.5-9B` (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`) and the best dev-selected hyperparameters per experiment group (`n = 10,254` total: `2,514` hard, `814` non-majority, `9,499` text-disjoint; identical raw sentences excluded from retrieval). `CC-CEDICT ∪ train` covers **10,254/10,254 (100.00%)** of `test` gold labels (mean 2.15 candidates/query, median 2, max 5, 216 single-candidate rows; candidate-scored $\beta=0$ tone-correction ceiling: **93.47%** overall, `1,155` tone-only errors).

### 1. Standalone Exact-Character Bucket Retrieval on `test` (`n = 10,254`)

| Encoder + Pooling | Overall hit@1 | Overall hit@5 | Overall hit@20 | Overall MRR | Hard hit@1 | Non-maj hit@1 | Non-maj hit@5 | Non-maj hit@20 | Text-disjoint hit@1 | Query Enc + Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MacBERT (`target`)** | **98.19%** (10,068) | **99.54%** (10,207) | **99.88%** (10,242) | **0.9880** | **94.75%** | **86.49%** (704/814) | **95.21%** (775/814) | **98.53%** (802/814) | **98.22%** | 2.47s + 0.59s |
| Qwen3-Embedding-0.6B (`last`, marked, no instr) | 96.45% (9,890) | 99.28% (10,180) | 99.85% (10,239) | 0.9776 | 89.58% | 77.52% (631/814) | 92.51% (753/814) | 98.28% (800/814) | 96.47% | 6.03s + 0.51s |
| MacBERT (`mean`) | 96.33% (9,878) | 99.23% (10,175) | 99.79% (10,232) | 0.9762 | 88.74% | 74.08% (603/814) | 91.40% (744/814) | 97.30% (792/814) | 96.34% | 2.31s + 0.50s |
| BGE-small (`cls`) | 96.30% (9,875) | 99.35% (10,187) | 99.82% (10,236) | 0.9765 | 88.90% | 75.18% (612/814) | 92.63% (754/814) | 98.03% (798/814) | 96.28% | 1.03s + 0.49s |

### 2. End-to-End `Qwen/Qwen3.5-9B` Comparison on `test` (`n = 10,254`)

| Method | Overall | Hard (n=2,514) | Non-majority (n=814) | Text-disjoint (n=9,499) | Invalid | Mean Prompt Tokens | Inference Time | Output Directory |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Train-majority baseline | 92.06% (9,440) | 71.64% | 0.00% | 92.09% | 0.00% | — | — | — |
| Memory vote alone (`uniform`, eligible bucket, no LLM) | 92.07% (9,441) | 71.68% | 0.12% | 92.10% | 0.00% | — | 0.2s | `results/qwen3.5-9b_test_memory_only_uniform` |
| MacBERT `target` 1-NN *(no LLM)* | 98.19% (10,068) | 94.75% | 86.49% | 98.22% | 0.00% | — | 3.1s *(enc+rank)* | `data/caches/macbert_target.npz` |
| Memory vote alone (`macbert_target`, $\tau=0.02$, no LLM) | 98.47% (10,097) | 95.47% | 87.10% | 98.52% | 0.00% | — | 3.0s *(enc+rank+vote)* | `results/qwen3.5-9b_test_memory_only_macbert_target` |
| Qwen 0-shot | 60.44% (6,198) | 48.33% | 39.07% | 60.48% | 7.66% | — | — | `results/qwen3.5-9b_test_0shot` |
| Qwen 0-shot *(candidate-scored, no dict, $\beta=0$)* | 79.47% (8,149) | 62.37% | 48.53% | 79.49% | 0.00% | 78.6 | 218.7s | `results/qwen3.5-9b_test_0shot_candidates` |
| Qwen 3-shot (train) | 71.94% (7,377) | 58.43% | 41.65% | 72.25% | 0.01% | 149.6 | 241.3s | `results/qwen3.5-9b_test_3shot` |
| Qwen 0-shot + CC-CEDICT | 79.72% (8,175) | 68.26% | 56.14% | 80.16% | 0.10% | — | — | `results/qwen3.5-9b_test_0shot_cedict` |
| Qwen 0-shot + CC-CEDICT *(candidate-scored, $\beta=0$)* | 82.20% (8,429) | 72.12% | 58.72% | 82.65% | 0.00% | 146.6 | 408.8s | `results/qwen3.5-9b_test_0shot_cedict_candidates` |
| Qwen 0-shot + CC-CEDICT *(constrained trie greedy, $\beta=0$)* | 82.51% (8,461) | 71.96% | 59.46% | 82.98% | 0.00% | 146.6 | 409.2s *(Stage-1)* | `results/qwen3.5-9b_test_token_jitrl_beta_zero_greedy` |
| Qwen 3-shot + CC-CEDICT | 80.14% (8,218) | 68.30% | 54.67% | 80.42% | 0.03% | 217.6 | 357.8s | `results/qwen3.5-9b_test_3shot_cedict` |
| Qwen + random per-reading (`k=5`, no dict) | 87.90% (9,013) | 84.92% | 82.56% | 87.90% | 0.24% | 328.8 | 559.5s | `results/qwen3.5-9b_test_rand_per_reading` |
| Qwen + CC-CEDICT + random per-reading (`k=5`) | 92.05% (9,439) | 89.10% | 86.73% | 92.04% | 0.04% | 387.9 | 644.0s | `results/qwen3.5-9b_test_cedict_rand_per_reading` |
| Token-Level JitRL `tone_only` ($\tau=0.02, \beta=4.0, \epsilon=0$) | 92.52% (9,487) | 85.88% | 70.88% | 92.93% | 0.00% | 146.6 | 412.0s *(offline)* | `results/qwen3.5-9b_test_token_jitrl_tone_only` |
| Token-Level JitRL `uniform` ($\beta=6.0, \epsilon=0$) | 93.22% (9,559) | 76.77% | 27.89% | 93.33% | 0.00% | 146.6 | 409.2s *(offline)* | `results/qwen3.5-9b_test_token_jitrl_uniform` |
| One-step JitRL (`uniform`, + CC-CEDICT, $\beta=4.0$) | 93.34% (9,571) | 77.37% | 35.38% | 93.43% | 0.00% | 146.6 | 408.9s | `results/qwen3.5-9b_test_jitrl_uniform` |
| Qwen + MacBERT `target` (`k=5`, no dict) | 95.77% (9,820) | 92.80% | 84.52% | 95.87% | 0.05% | 257.4 | 413.8s | `results/qwen3.5-9b_test_macbert_target_k5` |
| Qwen + CC-CEDICT + Qwen3-Embedding-0.6B (`last`, marked, no instr, `k=5`) | 95.91% (9,835) | 92.60% | 87.35% | 95.94% | 0.02% | 308.8 | 448.6s | `results/qwen3.5-9b_test_cedict_qwen3_emb_last_marked_k5` |
| Qwen + CC-CEDICT + MacBERT `target` (`k=5`) | 96.99% (9,945) | 94.27% | **88.45%** | 97.05% | 0.00% | 316.4 | 495.2s | `results/qwen3.5-9b_test_cedict_macbert_target_k5` |
| One-step JitRL (`macbert_target`, no dict, $\tau=0.02, \beta=6.0$) | 97.86% (10,035) | 94.03% | 83.17% | 97.91% | 0.00% | 78.6 | 221.6s | `results/qwen3.5-9b_test_jitrl_macbert_target_nodict` |
| One-step JitRL (`macbert_target`, + CC-CEDICT, $\tau=0.02, \beta=6.0$, pilot-selected) | 98.36% (10,086) | 95.47% | 86.12% | 98.38% | 0.00% | 146.6 | 411.7s | `results/qwen3.5-9b_test_jitrl_macbert_target` |
| One-step JitRL (`macbert_target`, + CC-CEDICT, $\tau=0.02, \beta=10.0$, matched to M5) | 98.49% (10,099) | 95.66% | 86.98% | 98.52% | 0.00% | 146.6 | 411.7s | `results/qwen3.5-9b_test_jitrl_macbert_target_beta10` |
| One-step JitRL (`macbert_target`, + CC-CEDICT, $\tau=0.02, \beta=10.0/1.1$, matched to M5 $\epsilon=0.1$) | 98.50% (10,100) | 95.70% | 87.10% | 98.53% | 0.00% | 146.6 | 411.8s | `results/qwen3.5-9b_test_jitrl_macbert_target_beta10_eps01` |
| Token-Level JitRL constrained beam $B=5$ (`max`, $\tau=0.02, \beta=15.0, \epsilon=0.05$) | 98.47% (10,097) | 95.39% | 86.86% | 98.52% | 0.00% | 146.6 | 412.0s *(offline)* | `results/qwen3.5-9b_test_token_jitrl_beam_max` |
| Token-Level JitRL constrained greedy (`max`, online KV, $\tau=0.02, \beta=10.0, \epsilon=0.1$) | 98.49% (10,099) | 95.62% | 86.98% | 98.53% | 0.00% | 146.6 | 225.2s | `results/qwen3.5-9b_test_token_jitrl_macbert_target_online` |
| Token-Level JitRL unconstrained full-vocab (`cedict_union_train`, online KV, $\tau=0.02, \beta=10.0, \epsilon=0.1$) | 98.49% (10,099) | 95.62% | 86.98% | 98.53% | 0.00% | 146.6 | 223.7s | `results/qwen3.5-9b_test_token_jitrl_macbert_target_unconstrained` |
| Token-Level JitRL unconstrained `train_only` (online KV, $\tau=0.02, \beta=10.0, \epsilon=0.1$) | 98.49% (10,099) | 95.62% | 86.98% | 98.53% | 0.00% | 146.6 | 223.7s | `results/qwen3.5-9b_test_token_jitrl_macbert_target_unconstrained_train_only` |
| LoRA (base-trained) + base zero-shot prompt | 98.54% (10,104) | 95.78% | 85.63% | 98.59% | 0.00% | 78.6 | 129.7s | `results/qwen3.5-9b_test_lora_full_eos` |
| LoRA (base-trained) + CC-CEDICT | 98.31% (10,081) | 95.07% | 84.52% | 98.38% | 0.00% | 146.6 | 231.2s | `results/qwen3.5-9b_test_lora_full_eos_cedict` |
| LoRA (CC-CEDICT-trained) + base zero-shot prompt *(mismatched)* | 16.30% (1,671) | 13.40% | 12.78% | 16.39% | 69.32% | 78.6 | 139.4s | `results/qwen3.5-9b_test_lora_cedict_eos_base` |
| **LoRA (CC-CEDICT-trained) + CC-CEDICT** | **98.71% (10,122)** | **96.42%** | **90.29%** | **98.75%** | **0.00%** | **146.6** | **253.6s** | `results/qwen3.5-9b_test_lora_cedict_eos_cedict` |

### Key `test` Takeaways

1. **Prompt-matched `LoRA (CC-CEDICT-trained) + CC-CEDICT` achieves the highest `test` accuracy on every slice, and confirms severe LoRA prompt overfitting.** Training LoRA with the CC-CEDICT `<RAG>` prompt raises `test` accuracy to **98.71%** (`10,122/10,254`, `96.42%` hard, **90.29%** non-majority, `98.75%` text-disjoint, `253.6s`)—beating `LoRA (base-trained) + base` (`98.54%`, `85.63%` non-majority) by +4.66 pp on `non-majority` and overtaking `Qwen + CC-CEDICT + MacBERT target (k=5)` (`88.45%`) as the top `non-majority` method. Evaluating the same adapter without `<RAG>` collapses to **16.30%** (`69.32%` invalid; 96.2% bare toneless syllables), confirming that the earlier `98.54% → 98.31%` dip for base-trained LoRA + CC-CEDICT was prompt mismatch rather than dictionary noise.
2. **Frozen-weight JitRL beats `LoRA + CC-CEDICT` on `test`, and Methods 4 & 5 tie in accuracy at matched $\beta$.** Both Method 4 One-Step JitRL (`98.36%` at pilot $\beta=6.0$; **98.49%** at $\beta=10.0$; **98.50%**, `10,100/10,254`, `87.10%` non-majority at $\beta=10.0/1.1$ matching Method 5's $\epsilon=0.1$ root scale) and Method 5 Token-Level JitRL (**98.49%**, `10,099/10,254`, `95.62%` hard, `86.98%` non-majority at $\tau=0.02, \beta=10.0, \epsilon=0.1$) outperform `LoRA + CC-CEDICT` (`98.31%`, `84.52%` non-majority) with zero fine-tuning and come within **4–5 queries** of `LoRA + base` (`98.54%`) while beating `LoRA + base` by **+1.35 to +1.47 pp** on `non-majority`. At matched $\beta$, Method 4 and Method 5 deliver virtually identical accuracy (1 query apart), while Method 5's single-prefill KV-cached decoding cuts latency by **1.84×** (`223.7s` vs. `411.8s`, faster than `LoRA + CC-CEDICT`'s `231.2s`) and generalizes without candidate masking.
3. **Unconstrained full-vocabulary Token-Level JitRL matches constrained decoding bit-for-bit on `test`.** At the dev-selected $\tau=0.02, \beta=10.0, \epsilon=0.1$, constrained, unconstrained `cedict_union_train`, and unconstrained `train_only` all achieve **98.49%** (`10,099/10,254`) with **0 invalid outputs** and **0 off-trie step-0 exits** (including on `train_only`, where 5 `test` queries have gold readings absent from `train`, 0/5 recovered).
4. **Target-token retrieval advantage holds on `test`.** Standalone `MacBERT (target)` beats `Qwen3-Embedding-0.6B` by **+1.74 pp** overall `hit@1` (**98.19%** vs. `96.45%`) and **+8.97 pp** `non-majority` `hit@1` (**86.49%** vs. `77.52%`), translating to a **+1.08 pp** end-to-end RAG gain (`96.99%` vs. `95.91%`).
