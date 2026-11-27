import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from polyphone.candidates import (
    answer_example,
    argmax_reading,
    build_candidate_inventory,
    candidates_for_char,
    prompt_ids,
    score_candidate_batch,
    softmax_scores,
)
from polyphone.cli import build_retrieval_cache, run_eval, run_jitrl as run_jitrl_cli
from polyphone.cli.config import load_json_config
from polyphone.examples import TrainIndex
from polyphone.jitrl import (
    BucketEntry,
    JitRLConfigFile,
    JitRLSweepConfigFile,
    adjust_candidate_scores,
    estimate_q_values,
    format_sweep_table,
    normalized_bucket_weights,
)
from polyphone.scoring import candidate_coverage, error_audit


class TinyChatTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, enable_thinking, add_generation_prompt, tokenize, return_dict):
        text = messages[0]["content"]
        return [2 + (ord(ch) % 10) for ch in text[:6]]

    def encode(self, reading, add_special_tokens):
        return [12 + (ord(ch) % 10) for ch in reading]


class FakeCandidateChatModel:
    max_new_tokens = 16
    enable_thinking = False
    do_sample = False

    def __init__(self, model_id, revision, adapter=None):
        self.model_id = model_id
        self.revision = "fake-rev"

    def score_candidates_batch(self, prompts, candidates_per_prompt, seq_batch_size=None):
        logits = []
        for idx, cands in enumerate(candidates_per_prompt):
            # Intentionally prefer hang2 on row 0, hang2 (wrong!) on row 1, chen2 on row 2.
            row_map = {}
            for cand in cands:
                if cand == "hang2":
                    row_map[cand] = -0.5 if idx == 0 else -0.4
                elif cand == "xing2":
                    row_map[cand] = -1.5 if idx == 0 else -0.8
                elif cand == "chen2":
                    row_map[cand] = -0.2
                else:
                    row_map[cand] = -4.0
            logits.append(row_map)
        return logits, [len(p) for p in prompts], 0.02


def _save_tiny_bert(model_dir: Path, texts):
    torch.manual_seed(0)
    chars = sorted({ch for text in texts for ch in text} | set("【】"))
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Split(pattern="", behavior="isolated")
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=128,
    )
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        pad_token_id=vocab["[PAD]"],
    )
    model = BertModel(config).eval()
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    fast_tok.save_pretrained(model_dir)
    return model_dir


class CandidateScoringTests(unittest.TestCase):
    def test_candidate_inventory_is_sorted_cedict_union_train(self):
        dictionary = {
            "行": {"xing2": ["walk"], "hang2": ["row"], "heng2": ["unused"]},
            "沉": {"chen2": ["sink"]},
        }
        train_counts = {
            "行": {"hang2": 10, "hang4": 1},
            "新": {"xin1": 3},
        }
        self.assertEqual(
            candidates_for_char("行", dictionary, train_counts),
            ["hang2", "hang4", "heng2", "xing2"],
        )
        inv = build_candidate_inventory(dictionary, train_counts)
        self.assertEqual(set(inv), {"沉", "新", "行"})
        self.assertEqual(list(inv), sorted(inv))
        self.assertEqual(inv["沉"], ["chen2"])
        self.assertEqual(inv["新"], ["xin1"])

    def test_argmax_tie_break_and_softmax_stability(self):
        self.assertEqual(argmax_reading({"xing2": -1.0, "hang2": -1.0}), "hang2")
        self.assertIsNone(argmax_reading({}))
        probs = softmax_scores({"hang2": -1000.0, "xing2": -1001.0})
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=10)
        self.assertAlmostEqual(probs["hang2"] / probs["xing2"], math.e, places=6)

    def test_score_candidate_batch_matches_naive_logprob_and_is_batch_invariant(self):
        torch.manual_seed(0)
        config = Qwen3_5TextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_conv_kernel_dim=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [1, 1, 1]},
        )
        model = Qwen3_5ForCausalLM(config).eval()
        tok = TinyChatTokenizer()
        prompts = ["prompt-A", "prompt-BB"]
        cands = [["hang2", "xing2", "le5"], ["chen2", "liao3"]]

        # Reference unbatched computation using full forward pass.
        expected = []
        with torch.no_grad():
            for prompt, row_cands in zip(prompts, cands, strict=True):
                prefix = prompt_ids(tok, prompt)
                row_scores = {}
                for reading in row_cands:
                    ex = answer_example(tok, prefix, reading)
                    ids = torch.tensor([ex["input_ids"]], dtype=torch.long)
                    logits = model(input_ids=ids, use_cache=False).logits[0].float().log_softmax(-1)
                    total = 0.0
                    for pos in range(len(prefix) - 1, len(ex["input_ids"]) - 1):
                        total += float(logits[pos, ex["input_ids"][pos + 1]].item())
                    row_scores[reading] = total
                expected.append(row_scores)

        for seq_bs in (1, 2, 5):
            scored, prompt_tokens, elapsed = score_candidate_batch(
                model, tok, prompts, cands, seq_batch_size=seq_bs
            )
            self.assertEqual(prompt_tokens, [6, 6])
            self.assertGreaterEqual(elapsed, 0.0)
            for got_map, exp_map in zip(scored, expected, strict=True):
                self.assertEqual(list(got_map), list(exp_map))
                for key in exp_map:
                    self.assertAlmostEqual(got_map[key], exp_map[key], places=4)

    def test_error_audit_and_candidate_coverage(self):
        records = [
            dict(gold="hang2", majority="hang2", hard=True, text_disjoint=True,
                 candidates=["hang2", "xing2"], prediction="hang2"),
            dict(gold="xing2", majority="hang2", hard=True, text_disjoint=True,
                 candidates=["hang2", "xing2"], prediction="hang2"),  # syllable + majority regression
            dict(gold="le5", majority="le5", hard=False, text_disjoint=True,
                 candidates=["le5", "liao3"], prediction="le2"),      # tone-only + neutral tone
            dict(gold="chen2", majority="chen2", hard=False, text_disjoint=False,
                 candidates=["chen2"], prediction=None),              # invalid
        ]
        audit = error_audit(records, "prediction")["overall"]
        self.assertEqual(audit["correct"], 1)
        self.assertEqual(audit["errors"], 3)
        self.assertEqual(audit["invalid"], 1)
        self.assertEqual(audit["tone_only_errors"], 1)
        self.assertEqual(audit["syllable_errors"], 1)
        self.assertEqual(audit["majority_regressions"], 1)
        self.assertEqual(audit["neutral_tone_errors"], 1)
        self.assertAlmostEqual(audit["tone_correction_ceiling"], 0.5)

        cov = candidate_coverage(records)
        self.assertEqual(cov["covered"], 4)
        self.assertEqual(cov["single_candidate"], 1)
        self.assertEqual(cov["size_stats"]["max"], 2)


class JitRLMathTests(unittest.TestCase):
    def test_full_bucket_similarity_and_uniform_q_values(self):
        # 4 rows in bucket (not truncated to top-k): 2 hang2 (sims 0.9, 0.1), 2 xing2 (sims 0.8, 0.7)
        bucket = BucketEntry(
            train_lines=(1, 2, 3, 4),
            labels=("hang2", "xing2", "xing2", "hang2"),
            similarities=np.array([0.9, 0.8, 0.7, 0.1], dtype=np.float64),
        )
        cands = ["hang2", "heng2", "xing2"]

        # Uniform weighting -> exact train frequencies in bucket; unseen heng2 gets 0.
        q_unif, w_unif = estimate_q_values(cands, bucket, weighting="uniform")
        np.testing.assert_allclose(w_unif, [0.25, 0.25, 0.25, 0.25])
        self.assertAlmostEqual(q_unif["hang2"], 0.5)
        self.assertAlmostEqual(q_unif["xing2"], 0.5)
        self.assertAlmostEqual(q_unif["heng2"], 0.0)

        # Similarity weighting at tau=0.1 -> manual softmax check over ALL 4 rows.
        tau = 0.1
        raw = np.exp(np.array([0.9, 0.8, 0.7, 0.1]) / tau)
        norm = raw / raw.sum()
        q_sim, w_sim = estimate_q_values(cands, bucket, weighting="similarity", temperature=tau)
        np.testing.assert_allclose(w_sim, norm, rtol=1e-10)
        self.assertAlmostEqual(q_sim["hang2"], float(norm[0] + norm[3]), places=10)
        self.assertAlmostEqual(q_sim["xing2"], float(norm[1] + norm[2]), places=10)
        self.assertAlmostEqual(q_sim["heng2"], 0.0)
        self.assertAlmostEqual(sum(q_sim.values()), 1.0, places=10)

        # Very large temperature approaches uniform; very small temperature stays finite (no overflow).
        q_hot, _ = estimate_q_values(cands, bucket, weighting="similarity", temperature=1e6)
        self.assertAlmostEqual(q_hot["hang2"], 0.5, places=5)
        q_cold, w_cold = estimate_q_values(cands, bucket, weighting="similarity", temperature=1e-4)
        self.assertTrue(np.isfinite(w_cold).all())
        self.assertAlmostEqual(q_cold["hang2"], 1.0, places=6)

    def test_adjust_candidate_scores_controls_and_baseline_invariance(self):
        opt_logits = {"hang2": -0.5, "heng2": -4.0, "xing2": -1.2}
        q_vals = {"hang2": 0.2, "heng2": 0.0, "xing2": 0.8}

        # beta=0 reproduces pure Qwen candidate-constrained argmax.
        pred0, adj0, probs0 = adjust_candidate_scores(opt_logits, q_vals, mode="jitrl", beta=0.0, bucket_size=10)
        self.assertEqual(pred0, "hang2")
        self.assertEqual(adj0, opt_logits)
        self.assertAlmostEqual(sum(probs0.values()), 1.0, places=10)

        # beta=2.0: hang2 -> -0.1, xing2 -> +0.4 -> flips to xing2!
        pred2, adj2, probs2 = adjust_candidate_scores(opt_logits, q_vals, mode="jitrl", beta=2.0, bucket_size=10)
        self.assertEqual(pred2, "xing2")
        self.assertAlmostEqual(adj2["hang2"], -0.1, places=10)
        self.assertAlmostEqual(adj2["xing2"], 0.4, places=10)
        self.assertAlmostEqual(adj2["heng2"], -4.0, places=10)

        # Adding a constant state baseline V(s) to every Q_hat_a cancels in softmax exactly.
        shifted_q = {k: v - 0.37 for k, v in q_vals.items()}
        pred_shift, _, probs_shift = adjust_candidate_scores(
            opt_logits, shifted_q, mode="jitrl", beta=2.0, bucket_size=10
        )
        self.assertEqual(pred_shift, pred2)
        for k in probs2:
            self.assertAlmostEqual(probs_shift[k], probs2[k], places=10)

        # Memory-vote-alone ignores Qwen logits completely.
        pred_mem, adj_mem, probs_mem = adjust_candidate_scores(
            opt_logits, q_vals, mode="memory_only", beta=None, bucket_size=10
        )
        self.assertEqual(pred_mem, "xing2")
        self.assertIsNone(adj_mem)
        self.assertEqual(probs_mem, q_vals)

        # Empty bucket fallback: jitrl falls back to z_a; memory_only abstains (None).
        empty = BucketEntry(train_lines=(), labels=(), similarities=np.empty(0, dtype=np.float64))
        q_empty, w_empty = estimate_q_values(["hang2", "xing2"], empty, weighting="similarity", temperature=0.1)
        self.assertEqual(len(w_empty), 0)
        self.assertEqual(q_empty, {"hang2": 0.0, "xing2": 0.0})
        pred_e, _, _ = adjust_candidate_scores({"hang2": -0.5, "xing2": -1.2}, q_empty, mode="jitrl", beta=5.0, bucket_size=0)
        self.assertEqual(pred_e, "hang2")
        pred_me, _, _ = adjust_candidate_scores(None, q_empty, mode="memory_only", beta=None, bucket_size=0)
        self.assertIsNone(pred_me)

    def test_json_config_validation(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            valid_single = tmp / "single.json"
            valid_single.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "candidate_scores": str(tmp / "preds.jsonl"),
                "mode": "jitrl",
                "weighting": "similarity",
                "temperature": 0.05,
                "beta": 2,
            }), encoding="utf-8")
            cfg = load_json_config(valid_single, JitRLConfigFile)
            self.assertEqual(cfg.temperature, 0.05)
            self.assertEqual(cfg.beta, 2.0)

            valid_sweep = tmp / "sweep.json"
            valid_sweep.write_text(json.dumps({
                "out_dir": str(tmp / "out_sweep"),
                "candidate_scores": str(tmp / "preds.jsonl"),
                "temperatures": [0.05, 1],
                "betas": [0, 1, 2.5],
            }), encoding="utf-8")
            scfg = load_json_config(valid_sweep, JitRLSweepConfigFile)
            self.assertEqual(scfg.temperatures, [0.05, 1.0])
            self.assertEqual(scfg.betas, [0.0, 1.0, 2.5])

            # Invalid: uniform weighting with temperature or retriever_cache
            bad1 = tmp / "bad1.json"
            bad1.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "candidate_scores": str(tmp / "preds.jsonl"),
                "mode": "jitrl",
                "weighting": "uniform",
                "temperature": 0.1,
                "beta": 2.0,
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(bad1, JitRLConfigFile)

            # Invalid: memory_only with beta
            bad2 = tmp / "bad2.json"
            bad2.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "mode": "memory_only",
                "weighting": "uniform",
                "beta": 1.0,
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(bad2, JitRLConfigFile)

            # Invalid: duplicate temperatures in sweep
            bad3 = tmp / "bad3.json"
            bad3.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "candidate_scores": str(tmp / "preds.jsonl"),
                "temperatures": [0.1, 0.1],
                "betas": [1.0],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(bad3, JitRLSweepConfigFile)


class JitRLEndToEndIntegrationTests(unittest.TestCase):
    def _write_split(self, directory, split, rows):
        (directory / f"{split}.sent").write_text(
            "\n".join(f"{s[:i]}▁{c}▁{s[i + 1:]}" for s, i, c, _ in rows) + "\n",
            encoding="utf-8",
        )
        (directory / f"{split}.lb").write_text(
            "\n".join(lb for _, _, _, lb in rows) + "\n",
            encoding="utf-8",
        )

    def _setup_fixture(self, tmp: Path):
        train_rows = [
            ("银行开门了。", 1, "行", "hang2"),
            ("这家银行很大。", 3, "行", "hang2"),
            ("工商银行网点。", 3, "行", "hang2"),
            ("银行的取款机暂时无法运行。", 11, "行", "xing2"),
            ("行人请走斑马线。", 0, "行", "xing2"),
            ("我步行去学校上课。", 2, "行", "xing2"),
            ("船沉下去了。", 1, "沉", "chen2"),
        ]
        pilot_rows = [
            ("银行的取款机暂时无法运行。", 1, "行", "hang2"),  # raw-text overlap with train line 4!
            ("我步行去学校。", 2, "行", "xing2"),
            ("石头沉到水底。", 2, "沉", "chen2"),
        ]
        self._write_split(tmp, "train", train_rows)
        self._write_split(tmp, "pilot", pilot_rows)
        cedict_path = tmp / "cedict.txt"
        cedict_path.write_text(
            "行 行 [hang2] /row/firm/\n"
            "行 行 [xing2] /to walk/to go/\n"
            "行 行 [heng2] /unused reading/\n"
            "沉 沉 [chen2] /to sink/\n",
            encoding="utf-8",
        )
        all_texts = [r[0] for r in train_rows + pilot_rows]
        model_dir = _save_tiny_bert(tmp / "tiny_bert", all_texts)
        cache_path = tmp / "caches" / "tiny_target.npz"
        with redirect_stdout(io.StringIO()):
            build_retrieval_cache.main([
                "--train-dir", str(tmp),
                "--model", str(model_dir),
                "--pooling", "target",
                "--batch-size", "4",
                "--out", str(cache_path),
            ])
        return cedict_path, cache_path

    def test_stage1_candidate_scoring_and_stage2_jitrl_and_sweep(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict, cache_path = self._setup_fixture(tmp)

            # CLI validation: --candidate-scoring requires --cedict
            with self.assertRaises(SystemExit) as ctx:
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--candidate-scoring",
                    "--out-dir", str(tmp / "bad_cand"),
                ])
            self.assertEqual(ctx.exception.code, 2)

            # Stage 1: run_eval.py --candidate-scoring
            cand_dir = tmp / "stage1_candidates"
            with mock.patch.object(run_eval, "ChatModel", FakeCandidateChatModel), redirect_stdout(io.StringIO()):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cedict", str(cedict),
                    "--candidate-scoring",
                    "--batch-size", "2",
                    "--out-dir", str(cand_dir),
                ])
            cand_summary = json.loads((cand_dir / "summary.json").read_text(encoding="utf-8"))
            cand_records = [
                json.loads(line)
                for line in (cand_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(cand_summary["candidate_scoring"])
            self.assertTrue(cand_summary["candidate_include_eos"])
            self.assertEqual(cand_summary["candidate_coverage"]["covered"], 3)
            self.assertEqual(cand_summary["model_scores"]["overall"]["correct"], 2)  # row 1 predicted hang2 != xing2
            self.assertEqual(cand_records[0]["candidates"], ["hang2", "heng2", "xing2"])
            self.assertAlmostEqual(sum(cand_records[0]["option_probabilities"].values()), 1.0, places=6)

            # Stage 2a: single similarity-weighted JitRL run via JSON config (with log_top_neighbors=2)
            single_cfg = tmp / "jitrl_single.json"
            single_out = tmp / "out_single"
            single_cfg.write_text(json.dumps({
                "out_dir": str(single_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "candidate_scores": str(cand_dir / "predictions.jsonl"),
                "retriever_cache": str(cache_path),
                "retriever_batch_size": 4,
                "mode": "jitrl",
                "weighting": "similarity",
                "temperature": 0.1,
                "beta": 2.0,
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                run_jitrl_cli.main(["--config", str(single_cfg)])
            single_summary = json.loads((single_out / "summary.json").read_text(encoding="utf-8"))
            single_records = [
                json.loads(line)
                for line in (single_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue((single_out / "run_config.json").is_file())
            self.assertEqual(single_summary["temperature"], 0.1)
            self.assertEqual(single_summary["beta"], 2.0)
            self.assertTrue(single_summary["retrieval"]["cache_hit"])
            # Row 0 shares raw sentence with train line 4 -> bucket has 5 eligible 行 rows (not 6), line 4 excluded!
            self.assertEqual(single_records[0]["bucket_size"], 5)
            self.assertEqual(len(single_records[0]["top_neighbors"]), 2)
            self.assertNotIn(4, [n["train_line"] for n in single_records[0]["top_neighbors"]])
            # Row 1 has all 6 行 train rows in bucket, Q_hat sums to 1.0, heng2 has Q_hat = 0.0.
            self.assertEqual(single_records[1]["bucket_size"], 6)
            self.assertAlmostEqual(sum(single_records[1]["q_values"].values()), 1.0, places=6)
            self.assertEqual(single_records[1]["q_values"]["heng2"], 0.0)

            # Stage 2b: single uniform memory-vote-alone control (no retriever cache or candidate_scores needed!)
            mem_cfg = tmp / "jitrl_mem_unif.json"
            mem_out = tmp / "out_mem_unif"
            mem_cfg.write_text(json.dumps({
                "out_dir": str(mem_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "mode": "memory_only",
                "weighting": "uniform",
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                run_jitrl_cli.main(["--config", str(mem_cfg)])
            mem_records = [
                json.loads(line)
                for line in (mem_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            # Row 0 eligible 行 bucket: 3 hang2, 2 xing2 -> Q_hat(hang2)=0.6 -> predicts hang2.
            self.assertAlmostEqual(mem_records[0]["q_values"]["hang2"], 0.6, places=6)
            self.assertEqual(mem_records[0]["prediction"], "hang2")
            self.assertIsNone(mem_records[0]["adjusted_logits"])

            # Stage 2c: sweep mode via JSON config
            sweep_cfg = tmp / "jitrl_sweep.json"
            sweep_out = tmp / "out_sweep"
            sweep_cfg.write_text(json.dumps({
                "out_dir": str(sweep_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "candidate_scores": str(cand_dir / "predictions.jsonl"),
                "retriever_cache": str(cache_path),
                "retriever_batch_size": 4,
                "temperatures": [0.05, 0.2],
                "betas": [0.5, 2.0],
                "include_uniform_control": True,
                "include_memory_only_control": True,
                "include_beta_zero_control": True,
                "select_metric": "overall",
                "save_best_predictions": True,
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                run_jitrl_cli.main(["--sweep", "--config", str(sweep_cfg)])
            sweep_summary = json.loads((sweep_out / "sweep_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(sweep_summary["best_by_arm"]),
                {"beta_zero", "memory_only_uniform", "memory_only_similarity", "jitrl_uniform", "jitrl_similarity"},
            )
            # 1 beta_zero + 1 mem_unif + 2 jitrl_unif + 2 mem_sim + 4 jitrl_sim = 10 entries
            self.assertEqual(len(sweep_summary["results"]), 10)
            self.assertTrue((sweep_out / "best" / "predictions.jsonl").is_file())
            self.assertTrue((sweep_out / "best" / "summary.json").is_file())
            # Best config written by sweep must validate as a standalone JitRLConfigFile.
            best_cfg_obj = load_json_config(sweep_out / "best" / "run_config.json", JitRLConfigFile)
            self.assertEqual(best_cfg_obj.mode, "jitrl")
            self.assertEqual(best_cfg_obj.weighting, "similarity")
            table = format_sweep_table(sweep_summary)
            self.assertIn("| jitrl_similarity |", table)

            # Non-empty out_dir protection
            with self.assertRaises(SystemExit) as ctx:
                run_jitrl_cli.main(["--config", str(single_cfg)])
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
