import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from polyphone.candidates import argmax_reading, score_candidate_tokens_batch
from polyphone.cli import build_retrieval_cache, run_eval, run_token_jitrl as run_token_jitrl_cli
from polyphone.cli.config import load_json_config
from polyphone.token_jitrl import (
    CandidateTrie,
    TokenJitRLConfigFile,
    TokenJitRLSweepConfigFile,
    decode_candidate_trie,
    decode_online_greedy_batch,
    decode_online_unconstrained_batch,
    estimate_step_q_values,
    extract_edge_vocab_logprobs,
    format_token_sweep_table,
    load_token_candidate_scores,
    run_token_jitrl,
    run_token_jitrl_sweep,
)
from polyphone.token_jitrl import (
    config as tj_config,
    decoding as tj_decoding,
    io as tj_io,
    online as tj_online,
    runner as tj_runner,
    sweep as tj_sweep,
    trie as tj_trie,
)
from tests.test_jitrl import _save_tiny_bert


class SubwordPinyinTokenizer:
    """Deterministic subword tokenizer mirroring Qwen3.5 BPE splits on tricky polyphones."""

    pad_token_id = 0
    eos_token_id = 1

    TOKEN_TABLE = {
        "hang2": [10, 2],       # ["hang", "2"]
        "heng2": [11, 2],       # ["heng", "2"]
        "xing2": [12, 2],       # ["xing", "2"]
        "de2": [13, 2],         # ["de", "2"]
        "de4": [13, 4],         # ["de", "4"]
        "de5": [13, 5],         # ["de", "5"]
        "dei3": [14, 3],        # ["dei", "3"]  (string prefix "de", different BPE token!)
        "hu2": [15, 2],         # ["hu", "2"]
        "huo2": [15, 16, 2],    # ["hu", "o", "2"]
        "huo4": [15, 16, 4],    # ["hu", "o", "4"]
        "da4": [17, 4],         # ["da", "4"]   (2 tokens + EOS)
        "dai4": [18, 19, 4],    # ["d", "ai", "4"] (3 tokens + EOS)
        "chen2": [20, 2],       # ["chen", "2"]
    }

    ID_TO_PIECE = {
        0: "",
        1: "<|im_end|>",
        2: "2",
        3: "3",
        4: "4",
        5: "5",
        6: "\n",
        7: "x",
        8: "ing",
        9: "xuan",
        10: "hang",
        11: "heng",
        12: "xing",
        13: "de",
        14: "dei",
        15: "hu",
        16: "o",
        17: "da",
        18: "d",
        19: "ai",
        20: "chen",
        29: "1",
    }

    def apply_chat_template(self, messages, enable_thinking, add_generation_prompt, tokenize, return_dict):
        text = messages[0]["content"]
        return [21 + (ord(ch) % 8) for ch in text[:7]]

    def encode(self, reading, add_special_tokens=False):
        if reading in self.TOKEN_TABLE:
            return list(self.TOKEN_TABLE[reading])
        return [21 + (ord(ch) % 8) for ch in reading]

    def decode(self, token_ids, skip_special_tokens=False):
        pieces = []
        for tok_id in token_ids:
            tok_int = int(tok_id)
            if skip_special_tokens and tok_int in (self.pad_token_id, self.eos_token_id):
                continue
            pieces.append(self.ID_TO_PIECE.get(tok_int, "?"))
        return "".join(pieces)


class TinyOnlineChatModel:
    max_new_tokens = 16
    enable_thinking = False
    do_sample = False

    def __init__(self, model_id, revision, adapter=None):
        torch.manual_seed(7)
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
        self.model = Qwen3_5ForCausalLM(config).eval()
        self.tokenizer = SubwordPinyinTokenizer()
        self.revision = "tiny-qwen-rev"

    def score_candidates_batch(self, prompts, candidates_per_prompt, seq_batch_size=None):
        logits, _, _, prompt_tokens, elapsed = self.score_candidate_tokens_batch(
            prompts, candidates_per_prompt, seq_batch_size=seq_batch_size
        )
        return logits, prompt_tokens, elapsed

    def score_candidate_tokens_batch(self, prompts, candidates_per_prompt, seq_batch_size=None):
        return score_candidate_tokens_batch(
            self.model,
            self.tokenizer,
            prompts,
            candidates_per_prompt,
            seq_batch_size=seq_batch_size,
        )


class TokenJitRLCoreTests(unittest.TestCase):
    def test_submodule_boundaries_reexport_cleanly(self):
        self.assertIs(CandidateTrie, tj_trie.CandidateTrie)
        self.assertIs(decode_candidate_trie, tj_decoding.decode_candidate_trie)
        self.assertIs(decode_online_greedy_batch, tj_online.decode_online_greedy_batch)
        self.assertIs(TokenJitRLConfigFile, tj_config.TokenJitRLConfigFile)
        self.assertIs(load_token_candidate_scores, tj_io.load_token_candidate_scores)
        self.assertIs(run_token_jitrl, tj_runner.run_token_jitrl)
        self.assertIs(run_token_jitrl_sweep, tj_sweep.run_token_jitrl_sweep)

    def test_candidate_trie_structure_and_tone_step_detection(self):
        tok = SubwordPinyinTokenizer()

        # 得: "de" branches into tones 2/4/5 (pure tone step); "dei" is a separate root token.
        trie_de = CandidateTrie.from_tokenizer(["de2", "de4", "de5", "dei3"], tok)
        self.assertEqual(trie_de.children[()], (13, 14))
        self.assertEqual(trie_de.children[(13,)], (2, 4, 5))
        self.assertEqual(trie_de.tone_steps, frozenset({(13,)}))

        # 和 subset: ("hu",) branches into "2" (hu2) vs "o" (huo2/huo4) -> syllable choice, NOT tone step!
        # ("hu", "o") branches into "2" vs "4" -> pure tone step!
        trie_hu = CandidateTrie.from_tokenizer(["hu2", "huo2", "huo4"], tok)
        self.assertNotIn((15,), trie_hu.tone_steps)
        self.assertEqual(trie_hu.tone_steps, frozenset({(15, 16)}))

        with self.assertRaises(ValueError):
            CandidateTrie.from_token_sequences({})
        with self.assertRaises(ValueError):
            CandidateTrie.from_token_sequences({"a1": [10, 1], "b1": [10, 1]})
        with self.assertRaises(ValueError):
            CandidateTrie.from_token_sequences({"a1": [1, 10, 1]})

    def test_bellman_max_fixes_shared_prefix_greedy_trap(self):
        tok = SubwordPinyinTokenizer()
        trie = CandidateTrie.from_tokenizer(["de2", "de5", "dei3"], tok)
        # Memory leaf weights: dei3 (0.45) beats both de2 (0.30) and de5 (0.25),
        # but de2 + de5 = 0.55 > 0.45!
        leaf_q = {"de2": 0.30, "de5": 0.25, "dei3": 0.45}
        # Neutral base logprobs so memory drives the choice cleanly.
        edge_logps = {
            ((), 13): -0.7,
            ((), 14): -0.7,
            ((13,), 2): -0.6,
            ((13,), 5): -0.8,
            ((13, 2), 1): 0.0,
            ((13, 5), 1): 0.0,
            ((14,), 3): 0.0,
            ((14, 3), 1): 0.0,
        }

        pred_sum, _, _, trace_sum = decode_candidate_trie(
            trie,
            leaf_q,
            edge_vocab_logprobs=edge_logps,
            mode="jitrl",
            beta=6.0,
            q_backup="sum",
            epsilon=0.0,
            beam_size=1,
            bucket_size=20,
            build_trace=True,
        )
        # Sum-aggregation falls into the greedy trap ("de" gets 0.55 > 0.45) and lands on "de2".
        self.assertEqual(pred_sum, "de2")
        self.assertAlmostEqual(trace_sum[0]["q_values"]["13"], 0.55, places=6)
        self.assertAlmostEqual(trace_sum[0]["q_values"]["14"], 0.45, places=6)

        pred_max, _, _, trace_max = decode_candidate_trie(
            trie,
            leaf_q,
            edge_vocab_logprobs=edge_logps,
            mode="jitrl",
            beta=6.0,
            q_backup="max",
            epsilon=0.0,
            beam_size=1,
            bucket_size=20,
            build_trace=True,
        )
        # Bellman max-backup assigns max(0.30, 0.25) = 0.30 < 0.45 to "de" and picks optimal "dei3"!
        self.assertEqual(pred_max, "dei3")
        self.assertAlmostEqual(trace_max[0]["q_values"]["13"], 0.30, places=6)
        self.assertAlmostEqual(trace_max[0]["q_values"]["14"], 0.45, places=6)

    def test_sparse_prefix_epsilon_shrinkage_and_zero_memory_fallback(self):
        tok = SubwordPinyinTokenizer()
        trie = CandidateTrie.from_tokenizer(["de2", "de4", "dei3"], tok)

        # Zero prefix mass on ("de",) -> Q_hat = 0 for all children so Qwen scores decide alone.
        q_zero, mass_zero = estimate_step_q_values(
            trie, (13,), {"de2": 0.0, "de4": 0.0, "dei3": 1.0}, q_backup="max", epsilon=0.05
        )
        self.assertEqual(mass_zero, 0.0)
        self.assertEqual(q_zero, {2: 0.0, 4: 0.0})

        # Tiny 1e-4 outlier on de4: unregularized epsilon=0 blows Q_hat(4) up to 1.0,
        # whereas epsilon=0.05 shrinks Q_hat(4) down to ~0.002!
        leaf_outlier = {"de2": 0.0, "de4": 1e-4, "dei3": 0.9999}
        q_unreg, _ = estimate_step_q_values(trie, (13,), leaf_outlier, q_backup="max", epsilon=0.0)
        q_damped, _ = estimate_step_q_values(trie, (13,), leaf_outlier, q_backup="max", epsilon=0.05)
        self.assertAlmostEqual(q_unreg[4], 1.0, places=6)
        self.assertLess(q_damped[4], 0.003)

    def test_tone_only_mode_preserves_qwen_syllable_and_fixes_tone(self):
        tok = SubwordPinyinTokenizer()
        trie = CandidateTrie.from_tokenizer(["de2", "de5", "dei3"], tok)
        # Qwen prefers syllable "de" over "dei", and wrongly prefers tone "2" over "5".
        edge_logps = {
            ((), 13): -0.2,      # Qwen prefers "de"
            ((), 14): -1.5,      # over "dei"
            ((13,), 2): -0.3,    # Qwen prefers de2
            ((13,), 5): -1.0,    # over de5
            ((13, 2), 1): 0.0,
            ((13, 5), 1): 0.0,
            ((14,), 3): 0.0,
            ((14, 3), 1): 0.0,
        }
        # Even if memory gives high weight to dei3 AND de5 > de2:
        leaf_q = {"de2": 0.05, "de5": 0.35, "dei3": 0.60}

        # Full token JitRL flips the syllable to dei3; tone_only keeps Qwen's syllable "de" and fixes tone -> de5!
        pred_full, _, _, _ = decode_candidate_trie(
            trie, leaf_q, edge_vocab_logprobs=edge_logps, mode="jitrl", beta=6.0, epsilon=0.05, bucket_size=10
        )
        pred_tone, _, _, trace_tone = decode_candidate_trie(
            trie,
            leaf_q,
            edge_vocab_logprobs=edge_logps,
            mode="tone_only",
            beta=6.0,
            epsilon=0.05,
            bucket_size=10,
            build_trace=True,
        )
        self.assertEqual(pred_full, "dei3")
        self.assertEqual(pred_tone, "de5")
        self.assertFalse(trace_tone[0]["is_tone_step"])
        self.assertTrue(trace_tone[1]["is_tone_step"])

    def test_beam_search_recovers_asymmetric_bpe_lookahead_and_matches_online_kv_cache(self):
        # Asymmetric BPE: da4 -> ["da", "4", EOS], dai4 -> ["d", "ai", "4", EOS].
        # At t=1, "d" has higher raw prob (-0.4 > -0.8) due to leakage to invalid "dao4",
        # but at t=2 "ai" given "d" has very low prob (-2.5)!
        tok = SubwordPinyinTokenizer()
        trie_da = CandidateTrie.from_tokenizer(["da4", "dai4"], tok)
        edge_logps = {
            ((), 17): -0.8,       # "da"
            ((), 18): -0.4,       # "d" (higher at step 1!)
            ((17,), 4): -0.1,     # "4" | "da" -> total da4 = -0.9
            ((17, 4), 1): 0.0,
            ((18,), 19): -2.5,    # "ai" | "d" -> total dai4 = -2.9
            ((18, 19), 4): 0.0,
            ((18, 19, 4), 1): 0.0,
        }
        leaf_q = {"da4": 0.5, "dai4": 0.5}
        greedy_pred, _, _, _ = decode_candidate_trie(
            trie_da, leaf_q, edge_vocab_logprobs=edge_logps, mode="jitrl", beta=0.0, beam_size=1
        )
        beam_pred, _, beam_score, _ = decode_candidate_trie(
            trie_da, leaf_q, edge_vocab_logprobs=edge_logps, mode="jitrl", beta=0.0, beam_size=5
        )
        self.assertEqual(greedy_pred, "dai4")
        self.assertEqual(beam_pred, "da4")
        self.assertAlmostEqual(beam_score, -0.9, places=6)

        # Verify online KV-cached greedy decoding matches offline score_candidate_tokens_batch + decode_candidate_trie
        # AND full beam (B=5, beta=0) matches complete-reading score_candidate_tokens_batch argmax!
        chat = TinyOnlineChatModel("tiny", "main")
        prompts = ["短句A", "更长一点的测试句子BBBBBB"]
        cands_batch = [["de2", "de4", "de5", "dei3"], ["hu2", "huo2", "huo4"]]
        leaf_qs = [
            {"de2": 0.1, "de4": 0.6, "de5": 0.1, "dei3": 0.2},
            {"hu2": 0.2, "huo2": 0.7, "huo4": 0.1},
        ]
        tries = [CandidateTrie.from_tokenizer(c, chat.tokenizer) for c in cands_batch]

        opt_logits, opt_ids, opt_lps, p_toks, _ = chat.score_candidate_tokens_batch(
            prompts, cands_batch, seq_batch_size=3
        )
        online_dec, online_ptoks, _ = decode_online_greedy_batch(
            chat.model,
            chat.tokenizer,
            prompts,
            tries,
            leaf_qs,
            [10, 10],
            mode="jitrl",
            beta=4.5,
            q_backup="max",
            epsilon=0.05,
            build_trace=True,
        )
        self.assertEqual(online_ptoks, p_toks)

        for idx, trie in enumerate(tries):
            edge_map = extract_edge_vocab_logprobs(trie, opt_ids[idx], opt_lps[idx])
            off_pred, off_seq, off_score, off_trace = decode_candidate_trie(
                trie,
                leaf_qs[idx],
                edge_vocab_logprobs=edge_map,
                mode="jitrl",
                beta=4.5,
                q_backup="max",
                epsilon=0.05,
                beam_size=1,
                bucket_size=10,
                build_trace=True,
            )
            on_pred, on_seq, on_score, on_trace = online_dec[idx]
            self.assertEqual(on_pred, off_pred)
            self.assertEqual(on_seq, off_seq)
            self.assertAlmostEqual(on_score, off_score, places=5)
            self.assertEqual(len(on_trace), len(off_trace))

            # Full trie beam at beta=0 must equal complete-reading option_logits argmax & score.
            b0_pred, _, b0_score, _ = decode_candidate_trie(
                trie,
                leaf_qs[idx],
                edge_vocab_logprobs=edge_map,
                mode="jitrl",
                beta=0.0,
                beam_size=5,
                bucket_size=10,
            )
            self.assertEqual(b0_pred, argmax_reading(opt_logits[idx]))
            self.assertAlmostEqual(b0_score, opt_logits[idx][b0_pred], places=5)

    def test_config_validation(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            # Both token_scores and model -> invalid
            bad = tmp / "bad.json"
            bad.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "token_scores": str(tmp / "scores.jsonl"),
                "model": "Qwen/Qwen3.5-9B",
                "mode": "jitrl",
                "weighting": "similarity",
                "temperature": 0.02,
                "beta": 6.0,
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(bad, TokenJitRLConfigFile)

            # memory_only without token_scores or tokenizer_path -> invalid
            bad_mem = tmp / "bad_mem.json"
            bad_mem.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "mode": "memory_only",
                "weighting": "uniform",
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(bad_mem, TokenJitRLConfigFile)

            # constrain_to_trie=False with offline token_scores -> invalid
            bad_uncon = tmp / "bad_uncon.json"
            bad_uncon.write_text(json.dumps({
                "out_dir": str(tmp / "out"),
                "token_scores": str(tmp / "scores.jsonl"),
                "mode": "jitrl",
                "constrain_to_trie": False,
                "weighting": "similarity",
                "temperature": 0.02,
                "beta": 6.0,
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(bad_uncon, TokenJitRLConfigFile)

    def test_unconstrained_subword_detour_rematches_trie_and_handles_invalid(self):
        """Verify 'x' -> 'ing' detour re-matches 'xing' trie node, and invalid/unseen outputs pass through."""
        tok = SubwordPinyinTokenizer()
        trie = CandidateTrie.from_tokenizer(["hang2", "heng2", "xing2"], tok)
        self.assertEqual(trie.text_to_prefix[""], ())
        self.assertEqual(trie.text_to_prefix["xing"], (12,))
        self.assertEqual(trie.text_to_prefix["xing2"], (12, 2))
        self.assertNotIn("x", trie.text_to_prefix)

        class ScriptedStepCausalLM(torch.nn.Module):
            """Deterministic 3-row scripted causal LM over vocab_size=32."""

            def __init__(self):
                super().__init__()
                self.device = torch.device("cpu")
                self.generation_config = type("GenCfg", (), {"eos_token_id": [1]})()
                self.call_idx = 0

            def forward(self, input_ids, attention_mask=None, cache=None, use_cache=True, logits_to_keep=None):
                bsz = input_ids.shape[0]
                logits = torch.full((bsz, 1, 32), -20.0)
                step = self.call_idx
                self.call_idx += 1

                # Row 0 (detour 'x' + 'ing' -> 'xing' -> tone '2' -> EOS):
                # Step 0: 'x' (7) is +10.0 vs 'xing' (12) = 0.0 -> even after +beta=6.0, 'x' (10.0) > 'xing' (~5.7)!
                # Step 1: off-trie ('x'), model emits 'ing' (8).
                # Step 2: 'x'+'ing' == 'xing' RE-MATCHES trie node (12,)!
                #         Model slightly prefers wrong tone '4' (4: 1.0 vs 2: 0.0),
                #         so resumed JitRL (+6.0 * Q_hat) flips choice from '4' to '2'!
                # Step 3: 'xing2' matches node (12, 2) -> emits EOS (1).
                if step == 0:
                    logits[0, 0, 7] = 10.0   # "x"
                    logits[0, 0, 12] = 0.0   # "xing"
                    # Row 1: strongly emits out-of-choices reading "xuan" (9)
                    logits[1, 0, 9] = 12.0
                    # Row 2: strongly emits bare invalid tone "4" (4)
                    logits[2, 0, 4] = 12.0
                elif step == 1:
                    logits[0, 0, 8] = 10.0   # "ing"
                    logits[1, 0, 29] = 10.0  # "1" -> "xuan1"
                    logits[2, 0, 6] = 10.0   # "\n" -> "4\n" (invalid!)
                elif step == 2:
                    logits[0, 0, 4] = 1.0    # wrong tone "4"
                    logits[0, 0, 2] = 0.0    # gold tone "2" (needs resumed JitRL boost to win!)
                    logits[1, 0, 1] = 10.0   # EOS for row 1
                    logits[2, 0, 1] = 10.0   # EOS for row 2
                else:
                    logits[:, 0, 1] = 10.0   # EOS

                return type("Out", (), {"logits": logits, "cache": ("fake_kv", step)})()

        leaf_q = {"hang2": 0.05, "heng2": 0.0, "xing2": 0.95}
        # First verify at beta=0 (no JitRL), Row 0 takes "x" + "ing" + "4" = "xing4" (wrong tone!).
        m_zero = ScriptedStepCausalLM()
        dec_zero, _, _ = decode_online_unconstrained_batch(
            m_zero,
            tok,
            ["p0", "p1", "p2"],
            [trie, trie, trie],
            [leaf_q, leaf_q, leaf_q],
            [20, 20, 20],
            mode="jitrl",
            beta=0.0,
            epsilon=0.05,
            build_trace=True,
        )
        self.assertEqual(dec_zero[0][0], "xing4")

        # Now with beta=6.0: Row 0 takes "x" (off-trie), pauses at "x", re-matches at "xing", and flips tone to "xing2"!
        m_jit = ScriptedStepCausalLM()
        dec_jit, _, _ = decode_online_unconstrained_batch(
            m_jit,
            tok,
            ["p0", "p1", "p2"],
            [trie, trie, trie],
            [leaf_q, leaf_q, leaf_q],
            [20, 20, 20],
            mode="jitrl",
            beta=6.0,
            epsilon=0.05,
            build_trace=True,
        )
        pred0, strict0, raw0, seq0, stop0, _, trace0 = dec_jit[0]
        self.assertEqual(pred0, "xing2")
        self.assertEqual(strict0, "xing2")
        self.assertEqual(raw0, "xing2")
        self.assertEqual(seq0, [7, 8, 2, 1])  # ["x", "ing", "2", EOS]
        self.assertEqual(stop0, 1)
        # Check step trace: step 0 matched "", step 1 ("x") did NOT match, step 2 ("xing") RE-MATCHED!
        self.assertTrue(trace0[0]["matched_trie"])
        self.assertFalse(trace0[0]["chosen_was_in_trie"])
        self.assertEqual(trace0[1]["decoded_prefix"], "x")
        self.assertFalse(trace0[1]["matched_trie"])
        self.assertEqual(trace0[1]["q_values"], {})
        self.assertEqual(trace0[2]["decoded_prefix"], "xing")
        self.assertTrue(trace0[2]["matched_trie"])
        self.assertEqual(trace0[2]["matched_trie_prefix"], [12])
        self.assertGreater(trace0[2]["q_values"]["2"], 0.85)

        # Row 1: unseen valid pinyin "xuan1" preserved as-is!
        self.assertEqual(dec_jit[1][0], "xuan1")
        # Row 2: invalid "4\n" parsed as None!
        self.assertIsNone(dec_jit[2][0])
        self.assertEqual(dec_jit[2][2], "4\n")


class TokenJitRLEndToEndIntegrationTests(unittest.TestCase):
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
            ("他跑得很快。", 2, "得", "de5"),
            ("干得漂亮极了。", 1, "得", "de5"),
            ("取得优异成绩。", 1, "得", "de2"),
            ("你得早点休息。", 1, "得", "dei3"),
            ("银行开门营业。", 1, "行", "hang2"),
            ("行人过斑马线。", 0, "行", "xing2"),
        ]
        pilot_rows = [
            ("她唱得非常好。", 2, "得", "de5"),
            ("我们步行回家。", 3, "行", "xing2"),
        ]
        self._write_split(tmp, "train", train_rows)
        self._write_split(tmp, "pilot", pilot_rows)
        cedict_path = tmp / "cedict.txt"
        cedict_path.write_text(
            "得 得 [de2] /obtain/\n"
            "得 得 [de4] /rare/\n"
            "得 得 [de5] /complement particle/\n"
            "得 得 [dei3] /must/\n"
            "行 行 [hang2] /bank/\n"
            "行 行 [heng2] /unused/\n"
            "行 行 [xing2] /walk/\n",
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

    def test_stage1_token_scores_offline_sweep_and_online_cli(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict, cache_path = self._setup_fixture(tmp)

            # 1. Stage 1 via run_eval.py --candidate-scoring saves option_token_ids & option_token_logprobs.
            stage1_dir = tmp / "stage1"
            with mock.patch.object(run_eval, "ChatModel", TinyOnlineChatModel), redirect_stdout(io.StringIO()):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cedict", str(cedict),
                    "--candidate-scoring",
                    "--batch-size", "2",
                    "--out-dir", str(stage1_dir),
                ])
            stage1_summary = json.loads((stage1_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(stage1_summary["candidate_token_logprobs"])

            # 2. Offline single run via run_token_jitrl CLI.
            offline_cfg = tmp / "offline.json"
            offline_out = tmp / "out_offline"
            offline_cfg.write_text(json.dumps({
                "out_dir": str(offline_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "token_scores": str(stage1_dir / "predictions.jsonl"),
                "retriever_cache": str(cache_path),
                "retriever_batch_size": 4,
                "mode": "jitrl",
                "weighting": "similarity",
                "temperature": 0.05,
                "beta": 6.0,
                "q_backup": "max",
                "epsilon": 0.05,
                "beam_size": 1,
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                run_token_jitrl_cli.main(["--config", str(offline_cfg)])

            # 3. Online KV-cached run with identical settings must match offline predictions & scores!
            online_cfg = tmp / "online.json"
            online_out = tmp / "out_online"
            online_cfg.write_text(json.dumps({
                "out_dir": str(online_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "model": "tiny-qwen",
                "batch_size": 2,
                "dict_in_prompt": True,
                "retriever_cache": str(cache_path),
                "retriever_batch_size": 4,
                "mode": "jitrl",
                "weighting": "similarity",
                "temperature": 0.05,
                "beta": 6.0,
                "q_backup": "max",
                "epsilon": 0.05,
                "beam_size": 1,
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            with mock.patch("polyphone.token_jitrl.runner.ChatModel", TinyOnlineChatModel), redirect_stdout(io.StringIO()):
                run_token_jitrl_cli.main(["--config", str(online_cfg)])

            off_preds = [
                json.loads(line)
                for line in (offline_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            on_preds = [
                json.loads(line)
                for line in (online_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            for off_rec, on_rec in zip(off_preds, on_preds, strict=True):
                self.assertEqual(off_rec["prediction"], on_rec["prediction"])
                self.assertEqual(off_rec["selected_token_ids"], on_rec["selected_token_ids"])
                self.assertAlmostEqual(off_rec["selected_score"], on_rec["selected_score"], places=5)

            # 3b. Unconstrained online CLI run (constrain_to_trie=False, candidate_source="train_only").
            uncon_cfg = tmp / "unconstrained.json"
            uncon_out = tmp / "out_unconstrained"
            uncon_cfg.write_text(json.dumps({
                "out_dir": str(uncon_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "model": "tiny-qwen",
                "batch_size": 2,
                "dict_in_prompt": True,
                "retriever_cache": str(cache_path),
                "retriever_batch_size": 4,
                "mode": "jitrl",
                "constrain_to_trie": False,
                "candidate_source": "train_only",
                "max_new_tokens": 8,
                "weighting": "similarity",
                "temperature": 0.05,
                "beta": 6.0,
                "q_backup": "max",
                "epsilon": 0.05,
                "beam_size": 1,
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            with mock.patch("polyphone.token_jitrl.runner.ChatModel", TinyOnlineChatModel), redirect_stdout(io.StringIO()):
                run_token_jitrl_cli.main(["--config", str(uncon_cfg)])
            uncon_summary = json.loads((uncon_out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(uncon_summary["constrain_to_trie"])
            self.assertEqual(uncon_summary["candidate_inventory"], "train_only")
            self.assertEqual(uncon_summary["max_new_tokens"], 8)

            # 4. Sweep CLI across max/sum, B=1/5, tone_only, uniform, memory_only, beta=0 controls.
            sweep_cfg = tmp / "sweep.json"
            sweep_out = tmp / "out_sweep"
            sweep_cfg.write_text(json.dumps({
                "out_dir": str(sweep_out),
                "split": "pilot",
                "pilot_dir": str(tmp),
                "train_dir": str(tmp),
                "cedict": str(cedict),
                "token_scores": str(stage1_dir / "predictions.jsonl"),
                "retriever_cache": str(cache_path),
                "retriever_batch_size": 4,
                "temperatures": [0.05],
                "betas": [2.0, 6.0],
                "epsilons": [0.05],
                "q_backups": ["max", "sum"],
                "beam_sizes": [1, 5],
                "include_beta_zero_controls": True,
                "include_uniform_control": True,
                "include_memory_only_control": True,
                "include_tone_only_ablation": True,
                "select_arm": "token_jitrl_greedy_max",
                "select_metric": "overall",
                "save_best_predictions": True,
                "log_top_neighbors": 2,
            }), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                run_token_jitrl_cli.main(["--sweep", "--config", str(sweep_cfg)])

            sweep_summary = json.loads((sweep_out / "sweep_summary.json").read_text(encoding="utf-8"))
            self.assertIn("beta_zero_greedy", sweep_summary["best_by_arm"])
            self.assertIn("beta_zero_beam", sweep_summary["best_by_arm"])
            self.assertIn("tone_only_similarity", sweep_summary["best_by_arm"])
            self.assertIn("token_jitrl_greedy_max", sweep_summary["best_by_arm"])
            self.assertIn("token_jitrl_greedy_sum", sweep_summary["best_by_arm"])
            self.assertIn("token_jitrl_beam_max", sweep_summary["best_by_arm"])
            best_cfg_loaded = load_json_config(sweep_out / "best" / "run_config.json", TokenJitRLConfigFile)
            self.assertEqual(best_cfg_loaded.q_backup, "max")
            self.assertEqual(best_cfg_loaded.beam_size, 1)
            table = format_token_sweep_table(sweep_summary)
            self.assertIn("| token_jitrl_greedy_max |", table)


if __name__ == "__main__":
    unittest.main()
