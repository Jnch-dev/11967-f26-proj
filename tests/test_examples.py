import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from polyphone.cedict import dictionary_context
from polyphone.cli import run_eval
from polyphone.examples import (
    TrainIndex,
    format_examples,
    mark_sentence,
    optional_rag_context,
    sample_per_reading,
    sample_same_char,
)
from polyphone.scoring import scores


class FakeChatModel:
    max_new_tokens = 16
    enable_thinking = False
    do_sample = False

    def __init__(self, model_id, revision):
        self.model_id = model_id
        self.revision = "fake-rev"

    def generate_batch_with_stops(self, prompts):
        return ["hang2\n" for _ in prompts], [len(p) for p in prompts], 0.05, [1] * len(prompts)


class ExamplesTest(unittest.TestCase):
    def setUp(self):
        self.train_rows = [
            # 行: 6 hang2, 2 xing2, 1 train-only reading hang4
            ("银行开门了。", 1, "行", "hang2"),
            ("这家银行很大。", 3, "行", "hang2"),
            ("去银行取钱。", 2, "行", "hang2"),
            ("工商银行网点。", 3, "行", "hang2"),
            ("第一行写名字。", 2, "行", "hang2"),
            ("银行业务繁忙。", 1, "行", "hang2"),
            ("银行的取款机暂时无法运行。", 11, "行", "xing2"),
            ("行人请走斑马线。", 0, "行", "xing2"),
            ("树行子很整齐。", 1, "行", "hang4"),
            # 沉: single CC-CEDICT reading chen2
            ("船沉下去了。", 1, "沉", "chen2"),
            ("他沉默了一会儿。", 1, "沉", "chen2"),
        ]
        self.index = TrainIndex.from_rows(self.train_rows)
        self.cedict = {
            "行": {
                "hang2": ["row", "firm"],
                "xing2": ["to walk"],
                "heng2": ["unused in train"],
            },
            "沉": {
                "chen2": ["to sink"],
            },
        }

    def test_mark_sentence_respects_position_for_repeated_char(self):
        sent = "银行的取款机暂时无法运行。"
        self.assertEqual(mark_sentence(sent, 1, "行"), "银【行】的取款机暂时无法运行。")
        self.assertEqual(mark_sentence(sent, 11, "行"), "银行的取款机暂时无法运【行】。")

    def test_sample_per_reading_caps_and_omits_raw_text_overlap(self):
        query = "银行的取款机暂时无法运行。"  # identical raw text to line 7 (xing2)
        sampled = sample_per_reading(
            self.index, "行", self.cedict["行"], query, random.Random(42), max_per_reading=5
        )
        # hang2: 5 of 6; xing2: 1 of 2 (line 7 omitted); heng2: 0; hang4: not in CC-CEDICT
        self.assertEqual(len(sampled), 6)
        self.assertEqual(sum(ex.label == "hang2" for ex in sampled), 5)
        self.assertEqual(sum(ex.label == "xing2" for ex in sampled), 1)
        self.assertTrue(all(ex.sentence != query for ex in sampled))
        self.assertEqual(len({ex.line for ex in sampled}), len(sampled))
        self.assertNotIn("hang4", {ex.label for ex in sampled})

    def test_sample_per_reading_skips_single_dictionary_reading(self):
        sampled = sample_per_reading(
            self.index, "沉", self.cedict["沉"], "海水很沉。", random.Random(42), max_per_reading=5
        )
        self.assertEqual(sampled, [])

    def test_sample_same_char_uses_full_same_char_bucket(self):
        query = "银行的取款机暂时无法运行。"
        sampled = sample_same_char(self.index, "行", query, random.Random(42), max_examples=5)
        self.assertEqual(len(sampled), 5)
        self.assertTrue(all(ex.sentence != query for ex in sampled))
        self.assertTrue(all(ex.char == "行" for ex in sampled))
        self.assertEqual(len({ex.line for ex in sampled}), 5)

        # Single-dictionary-reading characters still get examples in same-char mode (matching method 2).
        sampled_single = sample_same_char(self.index, "沉", "海水很沉。", random.Random(42), max_examples=5)
        self.assertEqual(len(sampled_single), 2)

        # Train-only reading (hang4) is eligible in same-char mode.
        all_eligible = sample_same_char(self.index, "行", query, random.Random(0), max_examples=20)
        self.assertIn("hang4", {ex.label for ex in all_eligible})

    def test_deterministic_with_seed(self):
        a = sample_per_reading(self.index, "行", self.cedict["行"], "测试行。", random.Random(7), 5)
        b = sample_per_reading(self.index, "行", self.cedict["行"], "测试行。", random.Random(7), 5)
        self.assertEqual(a, b)

    def test_format_examples_and_rag_context(self):
        ex = self.index.by_char["沉"][0]
        self.assertEqual(format_examples([ex]), "句子：船【沉】下去了。\n答案：chen2\n")

        # Dict only matches dictionary_context byte-for-byte.
        self.assertEqual(
            optional_rag_context("沉", readings=self.cedict["沉"]),
            dictionary_context("沉", self.cedict["沉"]),
        )
        # Examples only.
        self.assertEqual(
            optional_rag_context("沉", examples=[ex]),
            "<RAG>\n例句参考（沉）：\n句子：船【沉】下去了。\n答案：chen2\n</RAG>\n",
        )
        # Dict + examples in a single <RAG>...</RAG> block.
        self.assertEqual(
            optional_rag_context("沉", readings=self.cedict["沉"], examples=[ex]),
            "<RAG>\n词典参考（沉）：\nchen2 — to sink\n例句参考（沉）：\n句子：船【沉】下去了。\n答案：chen2\n</RAG>\n",
        )
        # Empty.
        self.assertEqual(optional_rag_context("沉"), "")
        self.assertEqual(optional_rag_context("沉", readings={}, examples=[]), "")

    def test_scores_includes_non_majority_and_text_disjoint(self):
        records = [
            dict(gold="hang2", majority="hang2", hard=True, text_disjoint=True, prediction="hang2"),
            dict(gold="xing2", majority="hang2", hard=True, text_disjoint=True, prediction="xing2"),
            dict(gold="xing2", majority="hang2", hard=True, text_disjoint=False, prediction="hang2"),
            dict(gold="chen2", majority="chen2", hard=False, text_disjoint=True, prediction=None),
        ]
        result = scores(records, "prediction")
        self.assertEqual(result["overall"]["correct"], 2)
        self.assertEqual(result["overall"]["total"], 4)
        self.assertEqual(result["hard"]["total"], 3)
        self.assertEqual(result["non_majority"]["total"], 2)
        self.assertEqual(result["non_majority"]["correct"], 1)
        self.assertEqual(result["text_disjoint"]["total"], 3)
        self.assertEqual(result["text_disjoint"]["correct"], 2)
        self.assertEqual(result["text_disjoint"]["invalid"], 1)


class RunEvalIntegrationTest(unittest.TestCase):
    def _write_split(self, directory, split, rows):
        (directory / f"{split}.sent").write_text(
            "\n".join(f"{s[:i]}▁{c}▁{s[i + 1:]}" for s, i, c, _ in rows) + "\n",
            encoding="utf-8",
        )
        (directory / f"{split}.lb").write_text(
            "\n".join(lb for _, _, _, lb in rows) + "\n",
            encoding="utf-8",
        )

    def _setup_fixture(self, tmp):
        train_rows = [
            ("银行开门了。", 1, "行", "hang2"),
            ("这家银行很大。", 3, "行", "hang2"),
            ("银行的取款机暂时无法运行。", 11, "行", "xing2"),
            ("行人请走斑马线。", 0, "行", "xing2"),
            ("船沉下去了。", 1, "沉", "chen2"),
        ]
        pilot_rows = [
            ("银行的取款机暂时无法运行。", 1, "行", "hang2"),  # raw text overlap with train line 3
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
        return cedict_path

    def test_per_reading_and_same_char_with_dict_inside_rag(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict = self._setup_fixture(tmp)

            for mode in ("per-reading", "same-char"):
                out_dir = tmp / f"out_{mode}"
                with mock.patch.object(run_eval, "ChatModel", FakeChatModel), redirect_stdout(io.StringIO()):
                    run_eval.main([
                        "--split", "pilot",
                        "--pilot-dir", str(tmp),
                        "--train-dir", str(tmp),
                        "--cedict", str(cedict),
                        "--random-examples", mode,
                        "--examples-k", "2",
                        "--seed", "42",
                        "--batch-size", "2",
                        "--out-dir", str(out_dir),
                    ])
                summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                records = [
                    json.loads(line)
                    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(summary["random_examples"], mode)
                self.assertTrue(summary["dict_in_prompt"])
                self.assertEqual(summary["examples_k"], 2)
                self.assertEqual(summary["seed"], 42)
                self.assertEqual(len(records), 3)
                # Row 0 has raw text overlap with train line 3; line 3 must never be sampled.
                self.assertFalse(records[0]["text_disjoint"])
                self.assertNotIn(3, records[0]["example_train_lines"])
                # Dict entry and example sentences must live in a single <RAG>...</RAG> block.
                self.assertEqual(records[0]["prompt"].count("<RAG>"), 1)
                self.assertEqual(records[0]["prompt"].count("</RAG>"), 1)
                rag_body = records[0]["prompt"].split("<RAG>\n", 1)[1].split("\n</RAG>\n", 1)[0]
                self.assertIn("词典参考（行）：", rag_body)
                self.assertIn("例句参考（行）：", rag_body)
                if mode == "per-reading":
                    self.assertEqual(records[0]["example_count"], 3)
                    self.assertEqual(records[1]["example_count"], 4)
                    self.assertEqual(records[2]["example_count"], 0)
                    self.assertNotIn("例句参考", records[2]["prompt"])
                    self.assertEqual(summary["example_counts"]["zero"], 1)
                else:
                    self.assertEqual(records[0]["example_count"], 2)
                    self.assertEqual(records[1]["example_count"], 2)
                    self.assertEqual(records[2]["example_count"], 1)
                    self.assertEqual(summary["example_counts"]["zero"], 0)

    def test_rag_examples_only_without_dict_entries(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict = self._setup_fixture(tmp)

            # same-char without --cedict
            out_same = tmp / "out_same_only"
            with mock.patch.object(run_eval, "ChatModel", FakeChatModel), redirect_stdout(io.StringIO()):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--random-examples", "same-char",
                    "--examples-k", "2",
                    "--seed", "42",
                    "--out-dir", str(out_same),
                ])
            recs_same = [
                json.loads(line)
                for line in (out_same / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertIn("<RAG>\n例句参考（行）：\n", recs_same[0]["prompt"])
            self.assertNotIn("词典参考", recs_same[0]["prompt"])

            # per-reading with --cedict and --no-dict-context
            out_pr = tmp / "out_pr_only"
            with mock.patch.object(run_eval, "ChatModel", FakeChatModel), redirect_stdout(io.StringIO()):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cedict", str(cedict),
                    "--no-dict-context",
                    "--random-examples", "per-reading",
                    "--examples-k", "2",
                    "--seed", "42",
                    "--out-dir", str(out_pr),
                ])
            summary_pr = json.loads((out_pr / "summary.json").read_text(encoding="utf-8"))
            recs_pr = [
                json.loads(line)
                for line in (out_pr / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertFalse(summary_pr["dict_in_prompt"])
            self.assertIn("<RAG>\n例句参考（行）：\n", recs_pr[0]["prompt"])
            self.assertNotIn("词典参考", recs_pr[0]["prompt"])
            # Single-reading char gets 0 examples and no empty <RAG> block.
            self.assertNotIn("<RAG>", recs_pr[2]["prompt"])

    def test_few_shot_preserves_original_prompt_format(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict = self._setup_fixture(tmp)
            out_dir = tmp / "out_few_shot"
            with (
                mock.patch.object(run_eval, "ChatModel", FakeChatModel),
                mock.patch.object(run_eval, "FEW_SHOT_TRAIN_LINES", (1, 4, 5)),
                redirect_stdout(io.StringIO()),
            ):
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--cedict", str(cedict),
                    "--few-shot",
                    "--limit", "1",
                    "--out-dir", str(out_dir),
                ])
            rec = json.loads((out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
            expected = (
                run_eval.PROMPT
                + "句子：银【行】开门了。\n答案：hang2\n"
                + "句子：【行】人请走斑马线。\n答案：xing2\n"
                + "句子：船【沉】下去了。\n答案：chen2\n"
                + "<RAG>\n词典参考（行）：\nhang2 — row; firm\nxing2 — to walk; to go\n</RAG>\n"
                + "句子：银【行】的取款机暂时无法运行。\n答案："
            )
            self.assertEqual(rec["prompt"], expected)

    def test_batch_size_invariance(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cedict = self._setup_fixture(tmp)
            outputs = []
            for bs in (1, 3):
                out_dir = tmp / f"out_bs{bs}"
                with mock.patch.object(run_eval, "ChatModel", FakeChatModel), redirect_stdout(io.StringIO()):
                    run_eval.main([
                        "--split", "pilot",
                        "--pilot-dir", str(tmp),
                        "--train-dir", str(tmp),
                        "--cedict", str(cedict),
                        "--random-examples", "per-reading",
                        "--seed", "123",
                        "--batch-size", str(bs),
                        "--out-dir", str(out_dir),
                    ])
                outputs.append([
                    json.loads(line)["example_train_lines"]
                    for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
                ])
            self.assertEqual(outputs[0], outputs[1])

    def test_cli_validation(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            self._setup_fixture(tmp)
            with self.assertRaises(SystemExit) as ctx:
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--random-examples", "per-reading",
                    "--out-dir", str(tmp / "out"),
                ])
            self.assertEqual(ctx.exception.code, 2)
            with self.assertRaises(SystemExit) as ctx:
                run_eval.main([
                    "--split", "pilot",
                    "--pilot-dir", str(tmp),
                    "--train-dir", str(tmp),
                    "--no-dict-context",
                    "--out-dir", str(tmp / "out2"),
                ])
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
