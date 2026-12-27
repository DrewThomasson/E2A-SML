"""The speaker model of ModernBookNLP (joint scoring) in place of the one of BookNLP.

Michel, Attali and Epure, Fast and Accurate Quotation Attribution in Literary Texts, 2026.
Inference only, rewritten from https://github.com/gasmichel/ModernBookNLP_QA (MIT) without torch_geometric, networkx and pandas.
"""

import os

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

encoder_id = 'answerdotai/ModernBERT-large'
repo_id = 'gasmichel/ModernBookNLP'
revision = 'd04801da0336dbec4e38126bc225f54563b1eb95'
model_file = 'ModernBERT_T2000.safetensors'
# as it was trained: windows of 2000 words, 512 of them shared with the next window
window_words = 2000
shared_words = 512
# pairs of a quote and a mention scored at once
score_batch = 4096

class ModernSpeakerModel(nn.Module):
    def __init__(self)->None:
        super().__init__()
        # the file has the weights of the encoder too: only its config is downloaded
        self.bert = ModernBertModel(ModernBertConfig.from_pretrained(encoder_id))
        size = self.bert.config.hidden_size
        # not used anymore, but the file has it
        self.virtualH = nn.Parameter(torch.zeros(1, size * 2))
        self.proj = nn.Sequential(nn.Linear(size * 4, size * 2), nn.BatchNorm1d(size * 2), nn.GELU(), nn.Linear(size * 2, 1))

    def forward(self, input_ids:torch.Tensor, quotes:torch.Tensor, mentions:torch.Tensor)->torch.Tensor:
        """A score for each quote (row) and mention (column) of one window, both given as first and last positions."""
        hidden = self.bert(input_ids=input_ids[None]).last_hidden_state[0]
        quotes, mentions = (torch.cat((hidden[spans[:, 0]], hidden[spans[:, 1]]), dim=-1) for spans in (quotes, mentions))
        rows = max(1, score_batch // len(mentions))
        scores = []
        for part in quotes.split(rows):
            pairs = torch.cat((part.repeat_interleave(len(mentions), dim=0), mentions.repeat(len(part), 1)), dim=-1)
            scores.append(self.proj(pairs).view(len(part), len(mentions)))
        return torch.cat(scores)

class ModernQuotationAttribution:
    """Same use as QuotationAttribution (bert_qa.py)."""

    def __init__(self, model_dir:str)->None:
        path = os.path.join(model_dir, model_file)
        if not os.path.isfile(path):
            print(f'downloading {model_file}')
            path = hf_hub_download(repo_id=repo_id, filename=model_file, revision=revision, local_dir=model_dir)
        self.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.model = ModernSpeakerModel()
        self.model.load_state_dict(load_file(path))
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_id)

    def _windows(self, tokens:list)->list:
        # [(first word, last word, input_ids, {word: (first position, last position)})], each one ends with a sentence
        windows = []
        start = 0
        paragraph = 0
        while start < len(tokens):
            end = min(start + window_words, len(tokens)) - 1
            while end + 1 < len(tokens) and tokens[end + 1].sentence_id == tokens[end].sentence_id:
                end += 1
            text, spans = '', []
            for token in tokens[start:end + 1]:
                if token.paragraph_id != paragraph:
                    text += '\n\n'
                    paragraph = token.paragraph_id
                spans.append((len(text), len(text) + len(token.text)))
                text += token.text + ' '
            encoded = self.tokenizer(text, return_offsets_mapping=True)
            positions, at = {}, 0
            offsets = [(i, a, b) for i, (a, b) in enumerate(encoded['offset_mapping']) if b > a]
            for word, (a, b) in enumerate(spans, start):
                while at < len(offsets) and offsets[at][2] <= a:
                    at += 1
                inside = at
                while inside < len(offsets) and offsets[inside][1] < b:
                    inside += 1
                if inside > at:
                    positions[word] = (offsets[at][0], offsets[inside - 1][0])
            windows.append((start, end, encoded['input_ids'], positions))
            if end == len(tokens) - 1:
                break
            start += window_words - shared_words
        return windows

    def tag(self, quotes:list, entities:list, tokens:list)->list:
        """For each quote the index in entities of the mention of its speaker, None without one."""
        attributions = [None] * len(quotes)
        best = [0.0] * len(quotes)
        people = [(i, entity[0], entity[1]) for i, entity in enumerate(entities) if entity[2].split('_', 1)[-1] == 'PER']
        for first, last, input_ids, positions in self._windows(tokens):
            def inside(spans:list)->list:
                # (index, first position, last position) of the ones this window has whole
                return [(i, positions[a][0], positions[b][1]) for i, a, b in spans if first <= a and b <= last and a in positions and b in positions]
            found = inside([(i, start, end) for i, (start, end) in enumerate(quotes)])
            mentions = inside(people)
            if not found or not mentions:
                continue
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16 if self.device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16, enabled=self.device == 'cuda'):
                scores = self.model(*(torch.tensor(x, device=self.device) for x in (input_ids, [q[1:] for q in found], [m[1:] for m in mentions])))
            # a quote is in two windows where they overlap: the surest answer
            for (i, *_), value, column in zip(found, *(x.tolist() for x in scores.float().softmax(dim=-1).max(dim=-1))):
                if value > best[i]:
                    best[i], attributions[i] = value, mentions[column][0]
        return attributions
