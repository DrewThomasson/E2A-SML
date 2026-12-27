import re
import unittest
from types import SimpleNamespace

import torch

from booknlp.english import modern_qa


class FakeTokenizer:
    # two positions for a word of more than three letters, one at each end for the special tokens
    def __call__(self, text:str, return_offsets_mapping:bool)->dict:
        offsets = [(0, 0)]
        for found in re.finditer(r'\S+', text):
            a, b = found.span()
            offsets += [(a, a + 3), (a + 3, b)] if b - a > 3 else [(a, b)]
        offsets.append((0, 0))
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


def attribution(scores:object)->modern_qa.ModernQuotationAttribution:
    model = object.__new__(modern_qa.ModernQuotationAttribution)
    model.device, model.tokenizer, model.model = 'cpu', FakeTokenizer(), scores
    return model


def words(text:str)->list:
    # one sentence per line, one paragraph per two lines
    return [SimpleNamespace(text=word, sentence_id=i, paragraph_id=i // 2) for i, line in enumerate(text.split('\n')) for word in line.split()]


class ModernSpeakerTests(unittest.TestCase):
    def test_words_find_their_positions(self):
        first, last, input_ids, positions = attribution(None)._windows(words('Tom waited .\n“ Hello ” said Ann .'))[0]
        self.assertEqual((first, last), (0, 8))
        # [special] Tom wai ted . “ Hel lo ” sai d Ann . [special]
        self.assertEqual(positions, {0: (1, 1), 1: (2, 3), 2: (4, 4), 3: (5, 5), 4: (6, 7), 5: (8, 8), 6: (9, 10), 7: (11, 11), 8: (12, 12)})

    def test_windows_end_with_a_sentence_and_overlap(self):
        tokens = words('\n'.join(['one two three four five six seven .'] * 1000))
        windows = attribution(None)._windows(tokens)
        self.assertEqual(windows[0][:2], (0, 1999))
        self.assertEqual(windows[1][0], modern_qa.window_words - modern_qa.shared_words)
        self.assertEqual(windows[-1][1], len(tokens) - 1)
        self.assertTrue(all((last + 1) % 8 == 0 for first, last, *_ in windows))

    def test_the_surest_window_gives_the_speaker(self):
        seen = []

        def scores(input_ids:torch.Tensor, quotes:torch.Tensor, mentions:torch.Tensor)->torch.Tensor:
            seen.append((len(quotes), len(mentions)))
            # sure of the last mention in the first window, of nothing in the others
            return torch.eye(len(mentions))[-1:].repeat(len(quotes), 1) * (9.0 if len(seen) == 1 else 0.1)

        tokens = words('\n'.join(['Tom met Ann there and she smiled .'] * 1000))
        quotes = [(1600, 1607), (7990, 7999)]
        entities = [(1592, 1592, 'PROP_PER', 'Tom'), (1594, 1594, 'PROP_PER', 'Ann'), (1595, 1595, 'NOM_LOC', 'there')]
        self.assertEqual(attribution(scores).tag(quotes, entities, tokens), [1, None])
        # both windows have the first quote. A place does not speak
        self.assertEqual(seen, [(1, 2), (1, 2)])

    def test_a_book_without_quotes_or_people(self):
        self.assertEqual(attribution(None).tag([], [], words('Nobody .')), [])
        self.assertEqual(attribution(None).tag([(0, 1)], [], words('Nobody .')), [None])


if __name__ == '__main__':
    unittest.main()
