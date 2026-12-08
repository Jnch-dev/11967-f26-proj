import unittest

import torch

from polyphone.candidates import answer_example, pad_answers
from polyphone.cpp_data import held_out_indices


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, reading, add_special_tokens):
        return [3, 4] if reading == "xing2" else [5]


class LoraTests(unittest.TestCase):
    def test_lora_uses_base_zero_shot_user_message(self):
        from unittest.mock import Mock
        from polyphone.lora import encode_rows

        tokenizer = Mock(eos_token_id=0)
        tokenizer.apply_chat_template.return_value = [1, 2]
        tokenizer.encode.return_value = [3, 4]
        examples = encode_rows([("银行运行", 3, "行", "xing2")], tokenizer)
        expected = ("请根据句意写出【】中单字的普通话拼音。只输出一个拼音音节，"
                    "声调用数字1到5表示，轻声用5，ü写作u:。\n句子：银行运【行】\n答案：")
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": expected}], enable_thinking=False,
            add_generation_prompt=True, tokenize=True, return_dict=False,
        )
        tokenizer.encode.assert_called_once_with("xing2", add_special_tokens=False)
        self.assertEqual(examples[0]["labels"], [-100, -100, 3, 4, 0])

    def test_lora_uses_cedict_rag_user_message_when_dictionary_provided(self):
        from unittest.mock import Mock
        from polyphone.lora import encode_rows

        tokenizer = Mock(eos_token_id=0)
        tokenizer.apply_chat_template.return_value = [1, 2]
        tokenizer.encode.return_value = [3, 4]
        dictionary = {"行": {"hang2": ["row"], "xing2": ["to walk"]}}
        examples = encode_rows([("银行运行", 3, "行", "xing2")], tokenizer, dictionary=dictionary)
        expected = (
            "请根据句意写出【】中单字的普通话拼音。只输出一个拼音音节，"
            "声调用数字1到5表示，轻声用5，ü写作u:。\n"
            "<RAG>\n"
            "词典参考（行）：\n"
            "hang2 — row\n"
            "xing2 — to walk\n"
            "</RAG>\n"
            "句子：银行运【行】\n答案："
        )
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": expected}], enable_thinking=False,
            add_generation_prompt=True, tokenize=True, return_dict=False,
        )
        self.assertEqual(examples[0]["labels"], [-100, -100, 3, 4, 0])

    def test_masks_prompt_and_right_padding(self):
        examples = [answer_example(Tokenizer(), [1, 2], "xing2"),
                    answer_example(Tokenizer(), [1], "hang2")]
        batch = pad_answers(examples, 0)
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, 3, 4, 0], [-100, 5, 0, -100, -100]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])

    def test_pilot_filter_uses_marked_occurrence(self):
        rows = [("行行", 0, "行", "xing2"), ("行行", 1, "行", "hang2")]
        self.assertEqual(held_out_indices(rows, [("行行", 0, "行", "hang2")]), [1])

    def test_kl_objective_matches_full_logits_on_answer_tokens(self):
        from tempfile import TemporaryDirectory

        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from polyphone.lora import AnswerTrainer, LoraTrainingArguments

        config = Qwen3_5TextConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, rope_parameters={"rope_type": "default", "rope_theta": 10000,
                                         "mrope_section": [1, 1, 1]},
        )
        model = get_peft_model(Qwen3_5ForCausalLM(config), LoraConfig(
            task_type="CAUSAL_LM", target_modules=["v_proj"], r=2, lora_alpha=4,
        ))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.fill_(0.5)
        batch = pad_answers([answer_example(Tokenizer(), [1, 2], "xing2"),
                             answer_example(Tokenizer(), [1], "hang2")], 0)
        with TemporaryDirectory() as tmp, torch.no_grad():
            args = LoraTrainingArguments(output_dir=tmp, use_cpu=True, report_to=[], kl_weight=0.05)
            trainer = AnswerTrainer(model=model, args=args)
            features = {k: v for k, v in batch.items() if k != "labels"}
            labels = batch["labels"][:, 1:]
            valid = labels != -100
            model.eval()
            with model.disable_adapter():
                base = model(**features).logits[:, :-1][valid].log_softmax(-1)
            adapted = model(**features).logits[:, :-1][valid].log_softmax(-1)
            ce = torch.nn.functional.nll_loss(adapted, labels[valid], reduction="sum")
            kl = (base.exp() * (base - adapted)).sum()
            model.train()
            loss = trainer.compute_loss(model, batch, num_items_in_batch=7)
            torch.testing.assert_close(loss, (ce + 0.05 * kl) / 7)
            torch.testing.assert_close(trainer.loss_totals, torch.stack((ce, kl, valid.sum())))
            self.assertTrue(model.training)
            args.kl_weight = 0.0
            torch.testing.assert_close(trainer.compute_loss(model, batch), ce / valid.sum())
            model.eval()
            torch.testing.assert_close(trainer.compute_loss(model, batch), ce / valid.sum())
