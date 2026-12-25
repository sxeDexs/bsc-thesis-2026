import unittest

from experiments.pilot.pilot import IGNORE, batch_rows, training_row


class ToyTokenizer:
    eos_token_id = ord("!")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        prompt = "Question: " + messages[1]["content"] + " Answer: "
        if add_generation_prompt:
            return prompt
        return prompt + messages[-1]["content"] + "!\n"

    def encode(self, text, *, add_special_tokens):
        return list(map(ord, text))

    def decode(self, tokens, *, clean_up_tokenization_spaces):
        return "".join(map(chr, tokens))


class TrainingMaskTests(unittest.TestCase):
    def test_prompt_answer_eos_and_padding(self):
        tokenizer = ToyTokenizer()
        rows = [training_row(tokenizer, {"id": answer, "train": "Q?", "answer": answer})
                for answer in ("Oak", "Maple")]
        inputs, attention, labels = batch_rows(rows, pad_id=0)
        for answer, ids, mask, targets in zip(("Oak", "Maple"), inputs, attention, labels, strict=True):
            start = targets.index(ord(answer[0]))
            self.assertEqual(targets[:start], [IGNORE] * start)
            self.assertEqual(targets[start:sum(mask)], list(map(ord, answer + "!")))
            self.assertEqual(ids[sum(mask):], [0] * (len(ids) - sum(mask)))
            self.assertTrue(all(label == IGNORE for label in targets[sum(mask):]))

    def test_overlong_answer_rejected(self):
        with self.assertRaises(AssertionError):
            training_row(ToyTokenizer(), {"id": "long", "train": "Q?", "answer": "a" * 256})
