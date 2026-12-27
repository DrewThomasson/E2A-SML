"""Find who says each speech of a book in any language, with an LLM."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable

from .llm_config import (
    ages, before_bytes, extract_bytes, genders, known_max, language_prompt, long_text_bytes, narrator_name, passage_bytes,
    passage_speeches, people_batch, people_extracts, people_prompt, same_prompt, speakers_prompt, system_prompt, teller_bytes, teller_extracts,
    teller_prompt, told_prompt, turns_back
)

# opening mark: what closes it. German closes with the mark English opens with, Swedish opens and closes with the same one
closers = {
    '"': '"', '“': '”"', '”': '”“', '„': '“”"‟', '«': '»', '»': '«»', '‹': '›', '›': '‹›', '「': '」', '『': '』', '｢': '｣', '〝': '〟〞', '＂': '＂'
}
single_closers = {"'": "'", '‘': "’'", '‚': '‘’'}
long_dashes = '—–―‒─⸺'
dash_line = re.compile(rf'\s*(?:[{long_dashes}]+|-{{1,2}}(?=\s*[^\W\d_]|\s*[¿¡]))')
# a dash that ends the speech: after its punctuation, or stuck to the word that follows (—La dejé aquí —respondió)
told_dash = re.compile(rf'(?:(?<=[,.!?…;:؟،。！？])\s*[{long_dashes}-]\s*|\s[{long_dashes}-])(?=[^\W\d_])')

wide = '\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef'
# any dash between two spaces: also a pause of the speaker (Je — enfin — ne sais pas)
any_dash = re.compile(rf'\s[{long_dashes}-]+\s+(?=[^\W\d_])')

def size(text:str)->int:
    return len(text.encode('utf-8'))

def has_words(text:str)->bool:
    return any(unicodedata.category(c)[0] in 'LN' for c in text)

def plain(text:str)->str:
    """What is compared of two texts: letters, marks and digits."""
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if unicodedata.category(c)[0] in 'LMN')

def shorten(text:str, limit:int=long_text_bytes)->str:
    """A long text without its middle: a quarter from its start, the rest from its end."""
    if size(text) <= limit:
        return text
    raw = text.encode('utf-8')
    return f"{raw[:limit // 4].decode('utf-8', errors='ignore')} [...] {raw[limit // 4 - limit:].decode('utf-8', errors='ignore')}"

def split_paragraphs(text:str)->list[str]:
    """The paragraphs of a text file, lines cut at a fixed width put together again."""
    lines = [line.strip() for line in text.replace('\ufeff', '').splitlines()]
    filled = sorted(len(line) for line in lines if line)
    # a line another one follows in its block. Cut at a width, they are nearly all as long as the longest ones
    inner = [len(line) for line, after in zip(lines, lines[1:]) if line and after]
    widest = filled[int(len(filled) * 0.95)] if filled else 0
    is_cut = len(inner) > 20 and widest <= 120 and sorted(inner)[len(inner) // 4] >= widest * 0.6
    paragraphs, block = [], []
    for line in [*lines, '']:
        if block and (not line or not is_cut or dash_line.match(line)):
            # Chinese and Japanese have no space between two lines
            paragraphs.append(' '.join(re.sub(rf'(?<=[{wide}])\n(?=[{wide}])', '', '\n'.join(block)).split()))
            block = []
        if line:
            block.append(line)
    return paragraphs

class SpeechFinder:
    """Where the speeches of a book are: between quotation marks, or in the lines that start with a dash."""

    def __init__(self, paragraphs:list[str])->None:
        text = '\n'.join(paragraphs)
        doubles = sum(text.count(mark) for mark in '"“„«「『') // (2 if text.count('"') > text.count('“') else 1)
        singles = len(re.findall(r"(?:^|(?<=[\s(—–]))['‘](?=\w)", text, re.MULTILINE))
        # British books: 'Good morning,' he said. In the others these are apostrophes, or a quote inside a speech
        self.closers = {**single_closers, **closers} if singles > max(5, 2 * doubles) else closers
        starts = [dash_line.match(paragraph) for paragraph in paragraphs]
        # one or two are a list or a signature
        self.has_dashes = sum(start is not None for start in starts) >= 3
        # French, the one language with a space inside its marks, also has « Oui, dit-il, je viens. »
        self.is_french = len(re.findall(r'«\s', text)) > text.count('«') / 2

    def find(self, paragraph:str)->list[tuple[int,int,bool]]:
        """(start, end, can the book tell something inside it) of each speech."""
        if self.has_dashes:
            start = dash_line.match(paragraph)
            if start and paragraph[start.end():].lstrip()[:1] not in self.closers:
                return [(start.end() - len(start.group().lstrip()), len(paragraph), True)]
        found = []
        opened = None
        for i, c in enumerate(paragraph):
            before, after = paragraph[i - 1:i], paragraph[i + 1:i + 2]
            if opened is not None:
                if c in self.closers[paragraph[opened]] and not (c in "'’" and after.isalnum()):
                    found.append((opened, i + 1, self.is_french and paragraph[opened] == '«'))
                    opened = None
            elif c in self.closers:
                if c == '"' and 'א' <= before <= 'ת' and 'א' <= after <= 'ת':
                    # a Hebrew abbreviation
                    continue
                if c in '”»›\'‘‚' and (before.isalnum() or not after or after.isspace()):
                    # a closing mark alone, an apostrophe
                    continue
                if c in single_closers and not re.search(rf'[{single_closers[c]}](?!\w)', paragraph[i + 1:]) and i:
                    continue
                opened = i
        if opened is not None:
            # it goes on in the next paragraph, or a « that only opens a dialogue with dashes
            found.append((opened, len(paragraph), self.has_dashes or self.is_french))
        return [(a, b, is_mixed) for a, b, is_mixed in found if has_words(paragraph[a:b])]

def cut_told(line:str, told:list[str])->list[tuple[bool,str]]:
    """A speech that the book interrupts as [(is it spoken, text)]: told is what the book tells in it."""
    spans = []
    for words in told:
        words = str(words).strip().strip(f'{long_dashes}-,.;: ')
        at = line.find(words) if has_words(words) else -1
        if at < 0:
            continue
        # with the dash and the spaces before it, the punctuation after it
        start = at - len(re.search(rf'[\s{long_dashes}-]*$', line[:at]).group())
        end = at + len(words)
        end += len(re.match(r'[^\w\s—–―‒─⸺¿¡-]*', line[end:]).group())
        closing = re.match(rf'\s?[{long_dashes}-](?=[,.;:!?…])[,.;:!?…]+|[{long_dashes}-](?=\s)', line[end:])
        end += len(closing.group()) if closing else 0
        spans.append((start, end))
    if not has_words(''.join(c for i, c in enumerate(line) if not any(start <= i < end for start, end in spans))):
        # somebody says something in it
        spans = []
    if not spans and dash_line.match(line):
        # the LLM saw nothing told, or copied the wrong words: the punctuation may show it
        start = (any_dash if any(has_words(str(words)) for words in told) else told_dash).search(line, len(dash_line.match(line).group()))
        if start and line[start.end()].islower():
            after = re.compile(rf'[{long_dashes}-](?=\s|[,.;:!?…]|$)[,.;:!?…]*|\s(?=[{long_dashes}-])').search(line, start.end())
            spans.append((start.start(), after.end() if after else len(line)))
    parts, done = [], 0
    for start, end in sorted(spans):
        if start < done:
            continue
        parts += [(True, line[done:start]), (False, line[start:end])]
        done = end
    parts.append((True, line[done:]))
    return [(is_spoken, text) for is_spoken, text in parts if text]

class LLMReader:
    """Reads a whole book: read() gives its paragraphs cut by speaker, and its characters."""

    def __init__(self, llm:object, cache_path:str|Path|None=None, progress:Callable[[str,int],None]|None=None)->None:
        self.llm = llm
        self.progress = progress if progress is not None else lambda message, percent: None
        # the answers so far: a book that was interrupted goes on where it was
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.cache = {}
        self.failed = 0
        if self.cache_path is not None and self.cache_path.is_file():
            for line in self.cache_path.read_text(encoding='utf-8').splitlines():
                try:
                    self.cache.update(json.loads(line))
                except ValueError:
                    # the last line, cut by the interruption
                    continue

    def _ask(self, prompt:str, schema:dict, max_tokens:int=1024)->dict:
        key = hashlib.md5(f'{self.llm.label}\n{json.dumps(schema)}\n{prompt}'.encode('utf-8')).hexdigest()
        if key not in self.cache:
            answer = self.llm.ask(system_prompt, prompt, schema, max_tokens)
            if answer is None:
                self.failed += 1
                return {}
            self.cache[key] = answer
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps({key: answer}, ensure_ascii=False) + '\n')
        return self.cache[key]

    def read(self, text:str)->dict:
        """{"segments": per paragraph [(speaker, text)], "characters": the narrator and the ones who speak, "language": ISO 639-3 code}."""
        paragraphs = split_paragraphs(text)
        finder = SpeechFinder(paragraphs)
        self.speeches = [finder.find(paragraph) for paragraph in paragraphs]
        self.paragraphs = paragraphs
        # {(paragraph, number of the speech in it): the name the LLM gave}, the same for what the book tells inside a speech
        self.speakers, self.told = {}, {}
        passages = self._passages()
        if not passages:
            self.progress('No speech found: neither quotation marks nor lines that start with a dash. The narrator reads everything.', 85)
        known = Counter()
        before = ''
        for i, passage in enumerate(passages):
            self.progress(f'Finding who speaks: passage {i + 1} of {len(passages)}, {len(known)} characters so far...', 10 + 75 * i // len(passages))
            self._read_passage(passage, before, known)
            self._read_told(passage)
            self._take_turns(passage)
            known.update(self.speakers[key] for key in self._keys(passage) if self.speakers[key] != narrator_name)
            before = self._tail(passage)
        names = self._merge([name for name, count in known.most_common()])
        self.speakers = {key: names.get(name, name) for key, name in self.speakers.items()}
        segments = [self._cut(p) for p in range(len(paragraphs))]
        counts = Counter(name for name in self.speakers.values() if name != narrator_name)
        # somebody of the story may tell it
        teller = next((name for name, kept in names.items() if kept == narrator_name), None)
        characters = [{"normalized_name": narrator_name, "inferred_gender": self.people[teller]['gender'] if teller else 'unknown', "inferred_age_category": 'unknown', "voice": None}]
        characters += [{"normalized_name": name, "inferred_gender": self.people[name]['gender'], "inferred_age_category": self.people[name]['age'], "voice": None} for name, count in counts.most_common()]
        if self.failed:
            self.progress(f'{self.llm.label} gave no usable answer to {self.failed} questions: check the voices of these passages.', 88)
        return {"segments": segments, "characters": characters, "language": self._language(text)}

    # ---------------------------------------------------------------------
    # who speaks
    # ---------------------------------------------------------------------
    def _passages(self)->list[list[tuple[int,int,int]]]:
        # passages of (paragraph, first speech, speech after the last one)
        passages, passage, count, length = [], [], 0, 0
        for p in range(len(self.paragraphs)):
            for first, last in self._pieces(p):
                piece = size(self._view(p, first, last))
                if passage and (count + last - first > passage_speeches or length + piece > passage_bytes):
                    passages.append(passage)
                    passage, count, length = [], 0, 0
                passage.append((p, first, last))
                count += last - first
                length += piece
        passages.append(passage)
        # narration at the end of a passage stays with it: who speaks is often told just after
        return [passage for passage in passages if any(last > first for p, first, last in passage)]

    def _pieces(self, p:int)->list[tuple[int,int]]:
        # a paragraph is only cut when it is too long alone
        paragraph, speeches = self.paragraphs[p], self.speeches[p]
        if len(speeches) <= passage_speeches and size(self._view(p, 0, len(speeches))) <= passage_bytes:
            return [(0, len(speeches))]
        pieces, first, length, start = [], 0, 0, 0
        for i, (a, b, _) in enumerate(speeches):
            piece = size(shorten(paragraph[start:a])) + size(shorten(paragraph[a:b]))
            if i > first and (i - first == passage_speeches or length + piece > passage_bytes):
                pieces.append((first, i))
                first, length = i, 0
            length += piece
            start = b
        return [*pieces, (first, len(speeches))]

    def _view(self, p:int, first:int, last:int, label:Callable[[int],tuple[str,str]]=lambda i: ('', ''))->str:
        # the text of these speeches and what is around them, label gives what to write before and after each one
        paragraph, speeches = self.paragraphs[p], self.speeches[p]
        start = speeches[first - 1][1] if first else 0
        parts = []
        for i in range(first, last):
            a, b, _ = speeches[i]
            before, after = label(i)
            parts += [shorten(paragraph[start:a]), before, shorten(paragraph[a:b]), after]
            start = b
        parts.append(shorten(paragraph[start:] if last == len(speeches) else ''))
        return ''.join(parts)

    @staticmethod
    def _keys(passage:list)->list[tuple[int,int]]:
        return [(p, i) for p, first, last in passage for i in range(first, last)]

    def _read_passage(self, passage:list, before:str, known:Counter)->None:
        keys = self._keys(passage)
        numbers = {key: str(n) for n, key in enumerate(keys, 1)}
        text = '\n\n'.join(self._view(p, first, last, lambda i: (f'[{numbers[p, i]}] ', '')) for p, first, last in passage)
        names = [name for name, count in known.most_common(known_max)]
        prompt = speakers_prompt.format(known=', '.join(names) or '(none yet)', before=before or '(start of the book)', text=text)
        schema = {"type": "object", "properties": {number: {"type": "string", "maxLength": 60} for number in numbers.values()}, "required": list(numbers.values()), "additionalProperties": False}
        answer = self._ask(prompt, schema, 100 + 40 * len(keys))
        seen = list(known)
        for key in keys:
            name = self._name(str(answer.get(numbers[key]) or ''), seen)
            self.speakers[key] = name
            seen.append(name)

    def _tail(self, passage:list)->str:
        # the end of a passage with who said what, for the next one
        tail = '\n\n'.join(self._view(p, first, last, lambda i: ('', f' <{self.speakers[p, i]}>')) for p, first, last in passage)
        if size(tail) > before_bytes:
            tail = tail.encode('utf-8')[-before_bytes:].decode('utf-8', errors='ignore')
            # from a whole word on, in the scripts that have spaces
            tail = tail[tail.find(' ') + 1:] if ' ' in tail[:60] else tail
        return tail

    def _read_told(self, passage:list)->None:
        # what the book tells inside the speeches of a passage
        lines = {}
        for p, first, last in passage:
            for i, (a, b, is_mixed) in enumerate(self.speeches[p][first:last], first):
                # one word has nothing to cut
                if is_mixed and len(self.paragraphs[p][a:b].strip('«» ' + long_dashes).split()) > 1:
                    lines[p, i] = shorten(self.paragraphs[p][a:b])
        if not lines:
            return
        numbers = {key: str(n) for n, key in enumerate(lines, 1)}
        told = {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 300}}
        schema = {"type": "object", "properties": {number: told for number in numbers.values()}, "required": list(numbers.values()), "additionalProperties": False}
        answer = self._ask(told_prompt.format(lines='\n'.join(f'[{numbers[key]}] {line}' for key, line in lines.items())), schema, 100 + 80 * len(lines))
        self.told.update({key: answer[number] for key, number in numbers.items() if isinstance(answer.get(number), list)})

    def _take_turns(self, passage:list)->None:
        # what a new paragraph means, that a small model often misses
        for p, first, last in passage:
            if first or not last or p == 0 or not self.speeches[p - 1]:
                continue
            name, name_before = self.speakers[p, 0], self.speakers[p - 1, len(self.speeches[p - 1]) - 1]
            if self._is_open(p - 1) and not dash_line.match(self.paragraphs[p]):
                # a speech left open goes on in the next paragraph, that opens it again. A dash is the answer of somebody else
                if not self.paragraphs[p][:self.speeches[p][0][0]].strip():
                    self.speakers[p, 0] = name_before
                continue
            # a paragraph that starts with a speech answers the one before, unless it names its speaker
            told = re.sub('<[^>]*>', '', self._told_line(p))
            if name == narrator_name or name != name_before or has_words(self.paragraphs[p][:self.speeches[p][0][0]]) or any(plain(word) in plain(told) for word in name.split() if len(plain(word)) > 1):
                continue
            others = (self.speakers.get((q, i)) for q in range(p - 1, max(-1, p - 1 - turns_back), -1) for i in reversed(range(len(self.speeches[q]))))
            other = next((other for other in others if other not in (None, name, narrator_name)), None)
            if other is not None:
                self.speakers.update({(p, i): other for i in range(last) if self.speakers[p, i] == name})

    def _tells(self, p:int)->bool:
        # has this paragraph words that are not spoken
        done, told = 0, ''
        for i, (a, b, is_mixed) in enumerate(self.speeches[p]):
            told += self.paragraphs[p][done:a]
            told += ''.join(text for is_spoken, text in cut_told(self.paragraphs[p][a:b], self.told.get((p, i), [])) if not is_spoken) if is_mixed else ''
            done = b
        return has_words(told + self.paragraphs[p][done:])

    def _is_open(self, p:int)->bool:
        # does the last speech of this paragraph go on in the next one. A line with a dash has no end mark
        if not self.speeches[p]:
            return False
        a, b, _ = self.speeches[p][-1]
        paragraph = self.paragraphs[p]
        return b == len(paragraph) and not dash_line.match(paragraph[a:]) and paragraph[b - 1] not in {**closers, **single_closers}.get(paragraph[a], '')

    @staticmethod
    def _name(name:str, known:list)->str:
        # as it was written the first time
        name = ' '.join(re.sub(r'[\[\]<>{}|]', ' ', name).split())
        same = plain(name)
        if not same or same == plain(narrator_name):
            return narrator_name
        return next((other for other in known if plain(other) == same), name)

    def _cut(self, p:int)->list[tuple[str,str]]:
        # the whole paragraph, by speaker
        paragraph = self.paragraphs[p]
        parts, done = [], 0
        for i, (a, b, is_mixed) in enumerate(self.speeches[p]):
            parts.append((narrator_name, paragraph[done:a]))
            speaker = self.speakers.get((p, i), narrator_name)
            if is_mixed and speaker != narrator_name:
                parts += [(speaker if is_spoken else narrator_name, text) for is_spoken, text in cut_told(paragraph[a:b], self.told.get((p, i), []))]
            else:
                parts.append((speaker, paragraph[a:b]))
            done = b
        parts.append((narrator_name, paragraph[done:]))
        segments = []
        for speaker, text in parts:
            if segments:
                # »Ja«, sagte er: no voice starts with a comma
                punctuation = re.match(r'[\s,.;:!?…،؛۔、。，！？]*', text).group()
                segments[-1] = (segments[-1][0], segments[-1][1] + punctuation)
                text = text[len(punctuation):]
            if segments and (segments[-1][0] == speaker or not has_words(text)):
                segments[-1] = (segments[-1][0], segments[-1][1] + text)
            elif segments and not has_words(segments[-1][1]):
                # a punctuation alone goes with the words that follow
                segments[-1] = (speaker, segments[-1][1] + text)
            else:
                segments.append((speaker, text))
        return [(speaker, text.strip()) for speaker, text in segments if text.strip()]

    # ---------------------------------------------------------------------
    # the characters
    # ---------------------------------------------------------------------
    def _extracts(self, name:str)->str:
        # where the text has this name, else what this character says
        keys = [key for key, speaker in self.speakers.items() if speaker == name]
        wanted = sorted(keys, key=lambda key: name not in self.paragraphs[key[0]])[:people_extracts]
        lines = []
        for p, i in wanted:
            a, b, _ = self.speeches[p][i]
            text = self.paragraphs[p]
            # what is around the speech tells more about the speaker than its middle
            lines.append(f'  {shorten(text[max(0, a - 120):a], extract_bytes // 3)}{shorten(text[a:b], extract_bytes // 3)}{shorten(text[b:b + 160], extract_bytes // 3)}')
        return '\n'.join(lines)

    def _merge(self, names:list[str])->dict[str,str]:
        """The gender and age of each name in self.people, and {name: the one it is replaced by}."""
        self.people = {name: {"gender": 'unknown', "age": 'adult'} for name in names}
        person = {"type": "object", "properties": {"gender": {"type": "string", "enum": genders}, "age": {"type": "string", "enum": ages}}, "required": ["gender", "age"], "additionalProperties": False}
        for start in range(0, len(names), people_batch):
            self.progress(f'Reading who the characters are ({start} of {len(names)})...', 85)
            batch = names[start:start + people_batch]
            numbers = [str(n) for n in range(1, len(batch) + 1)]
            answer = self._ask(people_prompt.format(extracts='\n\n'.join(f'[{n}] {name}\n{self._extracts(name)}' for n, name in zip(numbers, batch))), {"type": "object", "properties": {n: person for n in numbers}, "required": numbers, "additionalProperties": False}, 100 + 40 * len(batch))
            for n, name in zip(numbers, batch):
                found = answer.get(n) if isinstance(answer.get(n), dict) else {}
                self.people[name] = {"gender": found.get('gender') if found.get('gender') in genders else 'unknown', "age": found.get('age') if found.get('age') in ages else 'adult'}
        replaced = {}
        if len(names) > 1:
            listed = names[:80]
            schema = {"type": "object", "properties": {"groups": {"type": "array", "maxItems": 30, "items": {"type": "array", "maxItems": 5, "items": {"type": "integer"}}}}, "required": ["groups"], "additionalProperties": False}
            lines = '\n'.join(f"{n}. {name}" + (f" ({self.people[name]['gender']})" if self.people[name]['gender'] != 'unknown' else '') for n, name in enumerate(listed, 1))
            for group in self._ask(same_prompt.format(names=lines), schema, 700).get('groups') or []:
                members = sorted({n for n in group if isinstance(n, int) and 0 < n <= len(listed)}) if isinstance(group, list) else []
                # the first one speaks most
                for n in members[1:]:
                    kept, other = listed[members[0] - 1], listed[n - 1]
                    # a character with the voice of another one is worse than one with two voices
                    if kept not in replaced and other not in replaced and self._may_be_same(kept, other):
                        replaced[other] = kept
        for name in names:
            longer = self._longer_names(name, names)
            if len(longer) == 1:
                # the one who speaks most keeps the name
                kept, other = sorted((replaced.get(name, name), replaced.get(longer[0], longer[0])), key=names.index)
                if kept != other:
                    replaced = {**{n: kept if k == other else k for n, k in replaced.items()}, other: kept}
        teller = self._teller(names)
        if teller is not None:
            teller = replaced.get(teller, teller)
            replaced = {**{other: narrator_name if kept == teller else kept for other, kept in replaced.items()}, teller: narrator_name}
        return replaced

    def _longer_names(self, name:str, names:list[str])->list[str]:
        # Beaver: John Beaver, but not Mrs Beaver. Only capital letters tell a name from a description (the man, the old man)
        words = set(name.split())
        if self.people[name]['gender'] == 'unknown' or not all(word[0].isupper() for word in words):
            return []
        return [other for other in names if words < set(other.split()) and self.people[other]['gender'] == self.people[name]['gender']]

    def _may_be_same(self, name:str, other:str)->bool:
        both = {self.people[name]['gender'], self.people[other]['gender']} - {'unknown'}
        if len(both) == 2:
            return False
        # a common word or beginning: Tom and Tommy, Mr. Holmes and Sherlock Holmes
        words, others = ([plain(word) for word in text.split()] for text in (name, other))
        return any(a[:3] == b[:3] and min(len(a), len(b)) > 1 for a in words for b in others)

    def _teller(self, names:list[str])->str|None:
        # the speaker who tells the book as "I": the narrator's voice reads this one's speeches too
        told = [p for p in range(len(self.paragraphs)) if self.speeches[p] and self._tells(p)]
        if not names or len(told) < teller_extracts:
            return None
        votes = Counter()
        schema = {"type": "object", "properties": {"teller": {"type": "string", "enum": ['I', 'nobody']}, "name": {"type": "string", "maxLength": 60}}, "required": ["teller", "name"], "additionalProperties": False}
        for part in range(teller_extracts):
            text = ''
            for p in told[part * len(told) // teller_extracts:(part + 1) * len(told) // teller_extracts]:
                line = self._told_line(p)
                if text and size(text + line) > teller_bytes:
                    break
                text += shorten(line, teller_bytes // 2) + '\n'
            answer = self._ask(teller_prompt.format(names=', '.join(names[:known_max]), text=text), schema, 100)
            name = next((n for n in names if plain(n) == plain(str(answer.get('name') or ''))), None)
            if answer.get('teller') == 'I' and name is not None:
                votes[name] += 1
        # a main character must not lose their voice by mistake
        name, count = votes.most_common(1)[0] if votes else (None, 0)
        return name if count >= 2 and count > sum(votes.values()) / 2 else None

    def _told_line(self, p:int)->str:
        # a paragraph without the words of its speeches: they say "I" too
        done, line = 0, ''
        for i, (a, b, is_mixed) in enumerate(self.speeches[p]):
            line += self.paragraphs[p][done:a]
            parts = cut_told(self.paragraphs[p][a:b], self.told.get((p, i), [])) if is_mixed else [(True, '')]
            line += ''.join(f'“...” <{self.speakers[p, i]}>' if is_spoken else text for is_spoken, text in parts)
            done = b
        return line + self.paragraphs[p][done:]

    def _language(self, text:str)->str:
        paragraphs = sorted(self.paragraphs[:400], key=len, reverse=True)[:3]
        if not paragraphs:
            return ''
        schema = {"type": "object", "properties": {"language": {"type": "string", "maxLength": 40}, "code": {"type": "string", "minLength": 3, "maxLength": 3}}, "required": ["language", "code"], "additionalProperties": False}
        code = str(self._ask(language_prompt.format(text='\n\n'.join(paragraph[:400] for paragraph in paragraphs)), schema, 60).get('code') or '').lower()
        return code if re.fullmatch('[a-z]{3}', code) else ''
