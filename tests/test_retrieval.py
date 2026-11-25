import io
import json
import sys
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
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_retrieval_cache
import eval_retrieval
import run_eval
from polyphone.examples import TrainIndex
from polyphone.retrieval import (
    FrozenEncoder,
    SemanticRetriever,
    build_cache_metadata,
    corpus_fingerprint,
    format_encoder_input,
    load_vector_cache,
    pool_hidden_states,
    retrieval_metrics,
    save_vector_cache,
    target_token_indices,
    validate_vector_cache,
)


class FakeChatModel:
    max_new_tokens = 16
    enable_thinking = False
    do_sample = False

    def __init__(self, model_id, revision):
        self.model_id = model_id
        self.revision = "fake-rev"

    def generate_batch(self, prompts):
        return ["hang2\n" for _ in prompts], [len(p) for p in prompts], 0.05


def _save_tiny_bert(model_dir: Path, texts):
    """Create a deterministic tiny local BertModel + fast char-level tokenizer for offline tests."""
    torch.manual_seed(0)
    chars = sorted({ch for text in texts for ch in text} | set("【】指令：句子\n匹配用法。"))
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    # Split every single character into its own token with exact offsets.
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


class PoolingAndFormattingTest(unittest.TestCase):
    def test_format_encoder_input_offsets(self):
        sent = "银行的取款机暂时无法运行。"
        text, pos = format_encoder_input(sent, 1, "行")
        self.assertEqual(text, sent)
        self.assertEqual(pos, 1)
        self.assertEqual(text[pos], "行")

        text_m, pos_m = format_encoder_input(sent, 11, "行", mark_target=True)
        self.assertEqual(text_m, "银行的取款机暂时无法运【行】。")
        self.assertEqual(text_m[pos_m], "行")

        text_i, pos_i = format_encoder_input(
            sent, 11, "行", mark_target=True, instruction="匹配用法。"
        )
        self.assertTrue(text_i.startswith("指令：匹配用法。\n句子："))
        self.assertEqual(text_i[pos_i], "行")

        with self.assertRaises(ValueError):
            format_encoder_input(sent, 0, "行")
        with self.assertRaises(ValueError):
            format_encoder_input(sent, 99, "行")

    def test_target_token_indices_single_and_multi_subtoken(self):
        offsets = [(0, 0), (0, 1), (1, 2), (2, 5), (0, 0)]
        special = [1, 0, 0, 0, 1]
        self.assertEqual(target_token_indices(offsets, 1, special), [2])
        self.assertEqual(target_token_indices(offsets, 3, special), [3])

        # Multi-subtoken covering the same char span [1, 2)
        sub_offsets = [(0, 0), (0, 1), (1, 2), (1, 2), (2, 3), (0, 0)]
        self.assertEqual(target_token_indices(sub_offsets, 1), [2, 3])

        with self.assertRaises(ValueError):
            target_token_indices(offsets, 10, special)

    def test_pool_hidden_states_modes(self):
        # Batch of 2, seq_len 4, hidden_dim 3
        hidden = torch.tensor([
            [[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0], [9.0, 9.0, 9.0]],
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        ])
        # Row 0 right-padded (len 3), Row 1 left-padded (len 3)
        attn = torch.tensor([
            [1, 1, 1, 0],
            [0, 1, 1, 1],
        ])
        special = torch.tensor([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
        ])
        offsets = [
            [(0, 0), (0, 1), (0, 0), (0, 0)],
            [(0, 0), (0, 0), (0, 1), (0, 0)],
        ]

        # target pooling picks token 1 for row 0 ([0, 3, 0] -> [0, 1, 0]) and token 2 for row 1 ([0, 2, 0] -> [0, 1, 0])
        tgt = pool_hidden_states(
            hidden, attn, "target", offset_mapping=offsets, target_positions=[0, 0], special_tokens_mask=special
        )
        np.testing.assert_allclose(tgt.numpy(), [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-6)

        # multi-subtoken target pooling averages overlapping non-special tokens
        multi_offsets = [
            [(0, 0), (0, 1), (0, 1), (0, 0)],
            [(0, 0), (0, 0), (0, 1), (0, 0)],
        ]
        multi_special = torch.tensor([
            [1, 0, 0, 0],
            [0, 1, 0, 1],
        ])
        tgt_multi = pool_hidden_states(
            hidden, attn, "target", offset_mapping=multi_offsets, target_positions=[0, 0], special_tokens_mask=multi_special
        )
        # Row 0 averages [0, 3, 0] and [0, 0, 4] -> [0, 1.5, 2.0] -> L2 norm [0, 0.6, 0.8]
        np.testing.assert_allclose(tgt_multi.numpy(), [[0.0, 0.6, 0.8], [0.0, 1.0, 0.0]], atol=1e-6)

        # missing coverage raises ValueError
        with self.assertRaises(ValueError):
            pool_hidden_states(
                hidden, attn, "target", offset_mapping=offsets, target_positions=[5, 0], special_tokens_mask=special
            )

        # mean pooling excludes special tokens & pad -> same content tokens here
        mean = pool_hidden_states(hidden, attn, "mean", special_tokens_mask=special)
        np.testing.assert_allclose(mean.numpy(), [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-6)

        # cls pooling picks index 0
        cls_vec = pool_hidden_states(hidden, attn, "cls")
        np.testing.assert_allclose(cls_vec[0].numpy(), [1.0, 0.0, 0.0], atol=1e-6)

        # last pooling works for both right-padded (idx 2 -> [0,0,1]) and left-padded (idx 3 -> [0,0,1])
        last_vec = pool_hidden_states(hidden, attn, "last")
        np.testing.assert_allclose(last_vec.numpy(), [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-6)


class SemanticRetrieverAndCacheTest(unittest.TestCase):
    def setUp(self):
        self.train_rows = [
            ("银行开门了。", 1, "行", "hang2"),
            ("这家银行很大。", 3, "行", "hang2"),
            ("银行的取款机暂时无法运行。", 11, "行", "xing2"),
            ("行人请走斑马线。", 0, "行", "xing2"),
            ("船沉下去了。", 1, "沉", "chen2"),
        ]
        self.index = TrainIndex.from_rows(self.train_rows)
        # Hand-crafted vectors (intentionally non-unit to also test internal normalization)
        self.vectors = np.array([
            [2.0, 0.0, 0.0],   # line 1: 行 hang2
            [1.0, 1.0, 0.0],   # line 2: 行 hang2
            [1.0, 0.0, 0.0],   # line 3: 行 xing2 (raw text matches query below!)
            [0.0, 2.0, 0.0],   # line 4: 行 xing2
            [10.0, 0.0, 0.0],  # line 5: 沉 chen2 (different char!)
        ], dtype=np.float32)

    def test_exact_char_bucket_and_raw_text_exclusion_and_tiebreak(self):
        retriever = SemanticRetriever(self.index, self.vectors)
        query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        # Same raw sentence as line 3 -> line 3 MUST be excluded; line 5 is 沉 -> MUST be excluded.
        ranked = retriever.rank_bucket("行", query_vec, "银行的取款机暂时无法运行。")
        self.assertEqual([r.example.line for r in ranked], [1, 2, 4])
        self.assertAlmostEqual(ranked[0].score, 1.0, places=5)
        self.assertGreater(ranked[0].score, ranked[1].score)
        self.assertGreater(ranked[1].score, ranked[2].score)

        top2 = retriever.retrieve("行", query_vec, "银行的取款机暂时无法运行。", k=2)
        self.assertEqual([r.example.line for r in top2], [1, 2])

        # Tie-breaking: lines 1 and 3 both have vector proportional to [1, 0, 0] -> line 1 before line 3.
        ranked_tie = retriever.rank_bucket("行", query_vec, "另一个句子。")
        self.assertEqual([r.example.line for r in ranked_tie[:2]], [1, 3])

        # Unknown character -> empty list.
        self.assertEqual(retriever.retrieve("未", query_vec, "未见过。", k=5), [])

        # Zero-norm query or train vectors raise ValueError instead of silently yielding 0 scores.
        with self.assertRaises(ValueError):
            retriever.rank_bucket("行", np.zeros(3, dtype=np.float32), "测试。")
        bad_vecs = self.vectors.copy()
        bad_vecs[0] = 0.0
        with self.assertRaises(ValueError):
            SemanticRetriever(self.index, bad_vecs)

    def test_cache_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            cache_path = Path(tmp_str) / "train_cache.npz"
            meta = build_cache_metadata(
                self.index,
                self.vectors,
                model="hfl/chinese-macbert-base",
                revision="abc123",
                pooling="target",
                mark_target=False,
                encode_seconds=0.12,
            )
            save_vector_cache(cache_path, self.vectors, meta)
            loaded_vecs, loaded_meta = load_vector_cache(cache_path)
            np.testing.assert_allclose(loaded_vecs, self.vectors)
            self.assertEqual(loaded_meta["corpus_sha256"], corpus_fingerprint(self.train_rows))

            # Matching validation passes
            validate_vector_cache(
                loaded_vecs, loaded_meta, self.index,
                model="hfl/chinese-macbert-base", pooling="target", mark_target=False,
            )
            # Mismatches fail loudly
            with self.assertRaises(ValueError):
                validate_vector_cache(loaded_vecs, loaded_meta, self.index, pooling="mean")
            with self.assertRaises(ValueError):
                validate_vector_cache(loaded_vecs, loaded_meta, self.index, model="BAAI/bge-small-zh-v1.5")
            with self.assertRaises(ValueError):
                validate_vector_cache(loaded_vecs, loaded_meta, self.index, mark_target=True)
            other_index = TrainIndex.from_rows(self.train_rows[:-1])
            with self.assertRaises(ValueError):
                validate_vector_cache(loaded_vecs, loaded_meta, other_index)

    def test_retrieval_metrics_slices(self):
        records = [
            dict(gold="hang2", majority="hang2", hard=True, text_disjoint=True, example_readings=["hang2", "xing2"]),
            dict(gold="xing2", majority="hang2", hard=True, text_disjoint=True, example_readings=["hang2", "xing2"]),
            dict(gold="xing2", majority="hang2", hard=True, text_disjoint=False, example_readings=["hang2", "hang2"]),
        ]
        m = retrieval_metrics(records, ks=(1, 2))
        self.assertEqual(m["overall"]["hit@1"]["hits"], 1)
        self.assertEqual(m["overall"]["hit@2"]["hits"], 2)
        self.assertAlmostEqual(m["overall"]["mrr"], (1.0 + 0.5 + 0.0) / 3)
        self.assertEqual(m["non_majority"]["hit@1"]["hits"], 0)
        self.assertEqual(m["non_majority"]["hit@2"]["hits"], 1)
        self.assertEqual(m["text_disjoint"]["hit@2"]["hits"], 2)


class LocalBertEncoderAndPipelineTest(unittest.TestCase):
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
            ("银行的取款机暂时无法运行。", 11, "行", "xing2"),
            ("行人请走斑马线。", 0, "行", "xing2"),
            ("船沉下去了。", 1, "沉", "chen2"),
        ]
        pilot_rows = [
            ("银行的取款机暂时无法运行。", 1, "行", "hang2"),
            ("我步行去学校。", 2, "行", "xing2"),
            ("石头沉到水底。", 2, "沉", "chen2"),
        ]
        self._write_split(tmp, "train", train_rows)
        self._write_split(tmp, "pilot", pilot_rows)
        cedict_path = tmp / "cedict.txt"
        cedict_path.write_text(
            "行 行 [hang2] /row/firm/\n"
            "行 行 [xing2] /to walk/to go/\n"
            "沉 沉 [chen2] /to sink/\n",
            encoding="utf-8",
        )
        all_texts = [r[0] for r in train_rows + pilot_rows]
        model_dir = _save_tiny_bert(tmp / "tiny_bert", all_texts)
        return cedict_path, model_dir

    def test_target_pooling_distinguishes_repeated_char_in_same_sentence(self):
        sent = "银行的取款机暂时无法运行。"
        rows = [
            (sent, 1, "行", "hang2"),
            (sent, 11, "行", "xing2"),
        ]
        with tempfile.TemporaryDirectory() as tmp_str:
            model_dir = _save_tiny_bert(Path(tmp_str) / "tiny_bert", [sent])

            # Target pooling selects different contextual hidden states for position 1 vs 11
            enc_target = FrozenEncoder(str(model_dir), pooling="target")
            vecs_target, _ = enc_target.encode_rows(rows, batch_size=2)
            enc_target.close()
            self.assertEqual(vecs_target.shape, (2, 16))
            np.testing.assert_allclose(np.linalg.norm(vecs_target, axis=1), [1.0, 1.0], atol=1e-5)
            self.assertFalse(np.allclose(vecs_target[0], vecs_target[1], atol=1e-4))

            # Batch-size invariance
            enc_target_b1 = FrozenEncoder(str(model_dir), pooling="target")
            vecs_b1, _ = enc_target_b1.encode_rows(rows, batch_size=1)
            enc_target_b1.close()
            np.testing.assert_allclose(vecs_target, vecs_b1, atol=1e-5)

            # Mean pooling on natural unmarked sentence ignores target position -> identical vectors
            enc_mean = FrozenEncoder(str(model_dir), pooling="mean")
            vecs_mean, _ = enc_mean.encode_rows(rows, batch_size=2)
            enc_mean.close()
            np.testing.assert_allclose(vecs_mean[0], vecs_mean[1], atol=1e-5)

            # Last pooling with mark_target=True distinguishes marker positions
            enc_last = FrozenEncoder(
                str(model_dir), pooling="last", mark_target=True, query_instruction="匹配用法。"
            )
            vecs_last, _ = enc_last.encode_rows(rows, batch_size=2, is_query=True)
            enc_last.close()
            self.assertFalse(np.allclose(vecs_last[0], vecs_last[1], atol=1e-6))

    def test_build_cache_eval_retrieval_and_run_eval_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict, model_dir = self._setup_fixture(tmp)
            cache_path = tmp / "caches" / "tiny_target.npz"

            # 1. Build cache
            buf = io.StringIO()
            with redirect_stdout(buf):
                build_retrieval_cache.main([
                    "--train-dir", str(tmp),
                    "--model", str(model_dir),
                    "--pooling", "target",
                    "--batch-size", "2",
                    "--out", str(cache_path),
                ])
            cache_report = json.loads(buf.getvalue())
            self.assertTrue(cache_path.exists())
            self.assertEqual(cache_report["num_rows"], 5)
            self.assertEqual(cache_report["dim"], 16)
            self.assertEqual(cache_report["pooling"], "target")

            # 2. Standalone retrieval eval using cache (inherits model & pooling automatically!)
            ret_out = tmp / "ret_eval"
            buf = io.StringIO()
            with redirect_stdout(buf):
                eval_retrieval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cache", str(cache_path),
                    "--ks", "1,2,5",
                    "--batch-size", "2",
                    "--out-dir", str(ret_out),
                ])
            ret_summary = json.loads(buf.getvalue())
            self.assertTrue(ret_summary["cache_hit"])
            self.assertEqual(ret_summary["pooling"], "target")
            self.assertEqual(ret_summary["num_queries"], 3)
            self.assertIn("non_majority", ret_summary["metrics"])
            ret_records = [
                json.loads(line)
                for line in (ret_out / "retrieval.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            # Row 0 shares raw text with train line 3 -> line 3 excluded
            self.assertNotIn(3, ret_records[0]["example_train_lines"])

            # 3. Full run_eval.py with --semantic-examples + --cedict + cache
            eval_out = tmp / "eval_semantic"
            with mock.patch.object(run_eval, "ChatModel", FakeChatModel), redirect_stdout(io.StringIO()):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cedict", str(cedict),
                    "--semantic-examples",
                    "--retriever-cache", str(cache_path),
                    "--examples-k", "2",
                    "--batch-size", "2",
                    "--out-dir", str(eval_out),
                ])
            summary = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
            records = [
                json.loads(line)
                for line in (eval_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(summary["semantic_examples"])
            self.assertTrue(summary["retrieval"]["cache_hit"])
            self.assertEqual(summary["retrieval"]["pooling"], "target")
            self.assertEqual(summary["examples_k"], 2)
            self.assertIn("by_slice", summary["gold_in_examples"])
            self.assertIn("hit_at_1", summary["retrieval"])
            self.assertEqual(len(records), 3)
            # Raw-text overlap excluded
            self.assertFalse(records[0]["text_disjoint"])
            self.assertNotIn(3, records[0]["example_train_lines"])
            # Scores strictly descending and aligned with examples
            self.assertEqual(len(records[0]["example_scores"]), records[0]["example_count"])
            self.assertGreaterEqual(records[0]["example_scores"][0], records[0]["example_scores"][1])
            # Single <RAG> block containing both dict and retrieved examples
            self.assertEqual(records[0]["prompt"].count("<RAG>"), 1)
            rag_body = records[0]["prompt"].split("<RAG>\n", 1)[1].split("\n</RAG>\n", 1)[0]
            self.assertIn("词典参考（行）：", rag_body)
            self.assertIn("例句参考（行）：", rag_body)

            # 4. Batch-size invariance in run_eval.py
            eval_bs1 = tmp / "eval_semantic_bs1"
            with mock.patch.object(run_eval, "ChatModel", FakeChatModel), redirect_stdout(io.StringIO()):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cedict", str(cedict),
                    "--semantic-examples",
                    "--retriever-cache", str(cache_path),
                    "--examples-k", "2",
                    "--batch-size", "1",
                    "--out-dir", str(eval_bs1),
                ])
            records_bs1 = [
                json.loads(line)
                for line in (eval_bs1 / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [r["example_train_lines"] for r in records],
                [r["example_train_lines"] for r in records_bs1],
            )

            # 5. CLI validation: retriever flags without --semantic-examples, or cache mismatch
            with self.assertRaises(SystemExit) as ctx:
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--retriever-pooling", "mean",
                    "--out-dir", str(tmp / "bad1"),
                ])
            self.assertEqual(ctx.exception.code, 2)

            with self.assertRaises(SystemExit) as ctx:
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--semantic-examples",
                    "--retriever-cache", str(cache_path),
                    "--retriever-pooling", "mean",
                    "--out-dir", str(tmp / "bad2"),
                ])
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
