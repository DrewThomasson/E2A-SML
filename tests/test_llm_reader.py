import re
import tempfile
import unittest
from pathlib import Path

from sml_extractor.core import read_book_text
from sml_extractor.llm_config import llm_models
from sml_extractor.llm_reader import LLMReader, SpeechFinder, cut_told, split_paragraphs
from sml_extractor.sml_generator import clean_tts_text, generate_sml_output
from sml_extractor.voice_matcher import auto_assign_voices, voice_languages


class FakeLLM:
    label = 'fake'

    def __init__(self, speakers:list, people:dict|None=None, groups:list|None=None, told:list|None=None)->None:
        self.speakers = speakers
        self.told = told or []
        self.people = people or {}
        self.groups = groups or []
        self.prompts = []

    def ask(self, system:str, prompt:str, schema:dict, max_tokens:int=1024)->dict|None:
        self.prompts.append(prompt)
        fields = schema['properties']
        if 'groups' in fields:
            return {"groups": self.groups}
        if 'code' in fields:
            return {"language": 'French', "code": 'fra'}
        if 'teller' in fields:
            return {"teller": 'nobody', "name": ''}
        if fields and all('gender' in field.get('properties', {}) for field in fields.values()):
            names = dict(re.findall(r'^\[(\d+)\] (.+)$', prompt, re.MULTILINE))
            return {n: {"gender": self.people.get(name, 'unknown'), "age": 'adult'} for n, name in names.items()}
        if all(field['type'] == 'array' for field in fields.values()):
            return {n: [words for words in self.told if words in line] for n, line in re.findall(r'^\[(\d+)\] (.+)$', prompt, re.MULTILINE)}
        return {n: self.speakers.pop(0) for n in fields}


def speeches(text:str)->list[list[str]]:
    paragraphs = split_paragraphs(text)
    finder = SpeechFinder(paragraphs)
    return [[paragraph[a:b] for a, b, is_dash in finder.find(paragraph)] for paragraph in paragraphs]


class SpeechFinderTests(unittest.TestCase):
    def test_quotation_marks_of_every_script(self):
        for text, expected in (
            ('"Yes," he said. "No."', ['"Yes,"', '"No."']),
            ('“Yes,” he said.', ['“Yes,”']),
            ('„Ja“, sagte er. „Nein.“', ['„Ja“', '„Nein.“']),
            ('»Ja«, sagte er. »Nein.«', ['»Ja«', '»Nein.«']),
            ('»Ja», sanoi hän.', ['»Ja»']),
            ('”Ja”, sa han. ”Nej.”', ['”Ja”', '”Nej.”']),
            ('« Oui », dit-il. « Non. »', ['« Oui »', '« Non. »']),
            ('「はい」と彼は言った。', ['「はい」']),
            ('「『はい』と言った」', ['「『はい』と言った」']),
            ('«نعم» قال.', ['«نعم»']),
            ('הוא קרא את התנ"ך. "כן," אמר.', ['"כן,"']),
        ):
            with self.subTest(text=text):
                self.assertEqual(speeches(text), [expected])

    def test_single_quotes_only_when_the_book_speaks_with_them(self):
        british = "\n\n".join(["‘Don’t go,’ said Tom.", '‘It’s late.’', '‘I know the boys’ room,’ said Ann.', '‘No.’', '‘Yes.’', '‘Well.’'])
        self.assertEqual([len(found) for found in speeches(british)][:2], [1, 1])
        self.assertEqual(speeches(british)[0], ['‘Don’t go,’'])
        self.assertEqual(speeches("“It's the boys' room,” said Ann. 'Twas late."), [['“It\'s the boys\' room,”']])

    def test_dashes_need_three_lines(self):
        self.assertEqual(speeches('— Oui.\n\nIl part.'), [[], []])
        self.assertEqual(speeches('— Oui.\n\n— Non.\n\n— Si.\n\nIl part.'), [['— Oui.'], ['— Non.'], ['— Si.'], []])

    def test_lines_cut_at_a_width_are_put_together(self):
        words = ('the quick brown fox jumps over the lazy dog ' * 60).split()
        lines, line = [], ''
        for word in words:
            if len(line) + len(word) > 70:
                lines.append(line)
                line = ''
            line = f'{line} {word}'.strip()
        self.assertEqual(split_paragraphs('\n'.join([*lines, line, '', '“End.”'])), [' '.join(words), '“End.”'])
        self.assertEqual(split_paragraphs('\n'.join(['彼は静かに部屋を出て行ったのである'] * 25)), ['彼は静かに部屋を出て行ったのである' * 25])
        self.assertEqual(split_paragraphs('One line.\nAnother one.\n\nThe last.'), ['One line.', 'Another one.', 'The last.'])


class ToldTests(unittest.TestCase):
    def test_what_a_dash_line_tells(self):
        for line, told, expected in (
            ('— Où est la clé ? demanda Claire.', ['demanda Claire'], [(True, '— Où est la clé ?'), (False, ' demanda Claire.')]),
            ('— Да, — сказал он. — Иду.', ['сказал он'], [(True, '— Да,'), (False, ' — сказал он.'), (True, ' — Иду.')]),
            ('—La dejé aquí —respondió Ana—. No sé.', ['respondió Ana'], [(True, '—La dejé aquí'), (False, ' —respondió Ana—.'), (True, ' No sé.')]),
            # the LLM found nothing, or words that are not there
            ('—La dejé aquí —respondió Ana—. No sé.', [], [(True, '—La dejé aquí'), (False, ' —respondió Ana—.'), (True, ' No sé.')]),
            ('— Oui.', ['dit-elle'], [(True, '— Oui.')]),
            ('– Nyomok vannak a kertben – mondta.', ['monda'], [(True, '– Nyomok vannak a kertben'), (False, ' – mondta.')]),
            # the whole line is copied
            ('– Az asztalra – válaszolta Gábor.', ['– Az asztalra – válaszolta Gábor.'], [(True, '– Az asztalra'), (False, ' – válaszolta Gábor.')]),
            ('— Rien du tout.', ['Rien du tout.'], [(True, '— Rien du tout.')]),
            ('— Je — enfin — ne sais pas.', [], [(True, '— Je — enfin — ne sais pas.')]),
        ):
            with self.subTest(line=line, told=told):
                self.assertEqual(cut_told(line, told), expected)
                self.assertEqual(''.join(text for is_spoken, text in cut_told(line, told)), line)


class LLMReaderTests(unittest.TestCase):
    def test_a_french_dialogue(self):
        text = '— Où est la clé ? demanda Claire.\n\n— Sur la table, dit Julien.\n\n— Merci.\n\nElle sortit.'
        llm = FakeLLM(['Claire', 'Julien', 'claire'], {"Claire": 'female', "Julien": 'male'}, told=['demanda Claire', 'dit Julien'])
        data = LLMReader(llm).read(text)
        self.assertEqual(data['segments'], [
            [('Claire', '— Où est la clé ?'), ('Narrator', 'demanda Claire.')],
            [('Julien', '— Sur la table,'), ('Narrator', 'dit Julien.')],
            [('Claire', '— Merci.')],
            [('Narrator', 'Elle sortit.')],
        ])
        # nothing is asked about a line of one word
        self.assertNotIn('Merci', next(prompt for prompt in llm.prompts if 'the book tells' in prompt))
        self.assertEqual([(c['normalized_name'], c['inferred_gender']) for c in data['characters']], [('Narrator', 'unknown'), ('Claire', 'female'), ('Julien', 'male')])
        self.assertEqual(data['language'], 'fra')

    def test_french_marks_with_the_teller_inside(self):
        text = '« Où est la clé ? demanda Claire.\n\n— Sur la table.\n\n— Merci.\n\n— De rien. »\n\n« Viens, dit-elle, il est tard. »'
        data = LLMReader(FakeLLM(['Claire', 'Julien', 'Claire', 'Julien', 'Claire'], told=['demanda Claire', 'dit-elle'])).read(text)
        self.assertEqual(data['segments'][0], [('Claire', '« Où est la clé ?'), ('Narrator', 'demanda Claire.')])
        self.assertEqual(data['segments'][1], [('Julien', '— Sur la table.')])
        self.assertEqual(data['segments'][4], [('Claire', '« Viens,'), ('Narrator', 'dit-elle,'), ('Claire', 'il est tard. »')])

    def test_no_voice_starts_with_a_comma(self):
        data = LLMReader(FakeLLM(['Paul', 'Paul'])).read('»Ja«, sagte Paul, »ich komme«.')
        self.assertEqual(data['segments'], [[('Paul', '»Ja«,'), ('Narrator', 'sagte Paul,'), ('Paul', '»ich komme«.')]])

    def test_the_whole_text_is_kept(self):
        text = 'He came. “Go,” he said, “now!” And: (“well”) … “It goes on.\n\n“Here,” he said.\n\n“Who?”'
        data = LLMReader(FakeLLM(['Tom'] * 3 + ['Tom', 'Ann', 'Ann'])).read(text)
        self.assertEqual(''.join(''.join(text for name, text in paragraph) for paragraph in data['segments']).replace(' ', ''), text.replace(' ', '').replace('\n', ''))
        # a speech left open has one speaker, also in the next paragraph
        self.assertEqual(data['segments'][1][0], ('Tom', '“Here,”'))
        self.assertEqual(data['segments'][2], [('Ann', '“Who?”')])

    def test_a_speech_alone_answers_the_one_before(self):
        text = '“Where is it?” asked Ann.\n\n“On the table,” said Tom.\n\n“It is not.”\n\n“Then look again!” he said.\n\n“I did.”\n\n“It was a long day,\n\n“and a long night.”'
        data = LLMReader(FakeLLM(['Ann', 'Tom', 'Tom', 'Tom', 'Ann', 'Tom', 'Tom'])).read(text)
        self.assertEqual([paragraph[0][0] for paragraph in data['segments']], ['Ann', 'Tom', 'Ann', 'Tom', 'Ann', 'Tom', 'Tom'])

    def test_he_said_answers_too(self):
        text = '„Kde je klíč?“ zeptala se Tereza.\n\n„Na stole,“ odpověděl Jakub.\n\n„Tak ho někdo vzal!“ řekl Jakub.\n\n„Ano,“ řekla.'
        data = LLMReader(FakeLLM(['Tereza', 'Jakub', 'Jakub', 'Jakub'])).read(text)
        # Jakub is named twice in a row, then nobody
        self.assertEqual([paragraph[0][0] for paragraph in data['segments']], ['Tereza', 'Jakub', 'Jakub', 'Tereza'])

    def test_two_names_of_one_person(self):
        text = '\n\n'.join(['“One.”', '“Two.”', '“Three.”', '“Four.”', '“Five.”'])
        speakers = ['Tom', 'Tom', 'Tommy', 'Ann', 'Anna']
        data = LLMReader(FakeLLM(list(speakers), {"Tom": 'male', "Tommy": 'male', "Ann": 'female', "Anna": 'male'}, [[1, 2], [3, 4]])).read(text)
        # Ann and Anna are not of the same gender: left apart
        self.assertEqual([paragraph[0][0] for paragraph in data['segments']], ['Tom', 'Tom', 'Tom', 'Ann', 'Anna'])
        self.assertEqual([c['normalized_name'] for c in data['characters']], ['Narrator', 'Tom', 'Ann', 'Anna'])

    def test_a_name_and_the_full_name(self):
        people = {"Beaver": 'male', "John Beaver": 'male', "Mrs Beaver": 'female', "Ivan": 'male', "Ivan Petrov": 'male', "Ivan Orlov": 'male', "the man": 'male', "the old man": 'male'}
        reader = LLMReader(FakeLLM([], people))
        reader.paragraphs, reader.speeches, reader.speakers = [], [], {}
        # two persons may be Ivan, a description is not a name
        self.assertEqual(reader._merge(list(people)), {"John Beaver": 'Beaver'})
        # through a pair the LLM found
        reader = LLMReader(FakeLLM([], people, [[2, 9]]))
        reader.paragraphs, reader.speeches, reader.speakers = [], [], {}
        self.assertEqual(reader._merge([*people, 'Johnny']), {"John Beaver": 'Beaver', "Johnny": 'Beaver'})

    def test_who_tells_the_book_has_the_voice_of_the_narrator(self):
        class Teller(FakeLLM):
            def ask(self, system:str, prompt:str, schema:dict, max_tokens:int=1024)->dict|None:
                if 'teller' in schema['properties']:
                    # what is said is not shown
                    extract = prompt.split('"""')[1]
                    assert re.fullmatch(r'(“\.\.\.” <(Watson|Holmes|John Watson)> (I|he) said\.\n)+', extract.lstrip('\n').rstrip('\n') + '\n'), extract
                    return {"teller": 'I', "name": 'John Watson'}
                return super().ask(system, prompt, schema, max_tokens)

        llm = Teller(['Watson', 'Holmes', 'Watson', 'Holmes', 'Watson', 'Holmes', 'John Watson'], {"Watson": 'male', "John Watson": 'male', "Holmes": 'male'})
        data = LLMReader(llm).read('“One,” I said.\n\n“Two,” he said.\n\n“Three,” I said.\n\n“Four,” he said.\n\n“Five,” I said.\n\n“Six,” he said.\n\n“Seven,” I said.')
        self.assertEqual([paragraph[0][0] for paragraph in data['segments']], ['Narrator', 'Holmes', 'Narrator', 'Holmes', 'Narrator', 'Holmes', 'Narrator'])
        self.assertEqual([(c['normalized_name'], c['inferred_gender']) for c in data['characters']], [('Narrator', 'male'), ('Holmes', 'male')])
        english = {"adult": {"female": ['voices/eng/adult/female/b.wav'], "male": ['voices/eng/adult/male/c.wav']}}
        self.assertEqual(auto_assign_voices(data['characters'][:1], english), {"Narrator": 'voices/eng/adult/male/c.wav'})

    def test_an_interrupted_book_goes_on(self):
        text = '\n\n'.join(f'“Speech {i}.”' for i in range(30))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'cache', 'book.jsonl')
            first = FakeLLM(['Tom'] * 30)
            data = LLMReader(first, path).read(text)
            lines = path.read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), len(first.prompts))
            # the last answer was being written
            path.write_text('\n'.join([*lines[:-1], lines[-1][:20]]), encoding='utf-8')
            second = FakeLLM([])
            self.assertEqual(LLMReader(second, path).read(text), data)
            self.assertEqual(len(second.prompts), 1)

    def test_no_question_is_too_long(self):
        class Measuring(FakeLLM):
            def ask(self, system:str, prompt:str, schema:dict, max_tokens:int=1024)->dict|None:
                fields = schema['properties']
                self.speakers = ['Tom'] * len(fields)
                return super().ask(system, prompt, schema, max_tokens)

        for text in (
            # a book in one paragraph, a speech of several pages, a short one between long narrations
            '“हाँ, मैं आ रहा हूँ।” उसने कहा और चला गया। ' * 3000,
            '“' + 'He told a long story. ' * 3000 + '”\n\n“Yes.”',
            ('The road was long. ' * 900 + '“Yes.” ') * 5,
        ):
            with self.subTest(text=text[:20]):
                llm = Measuring([])
                data = LLMReader(llm).read(text)
                self.assertLess(max(len(prompt.encode('utf-8')) for prompt in llm.prompts), 16000)
                self.assertEqual(''.join(part for paragraph in data['segments'] for name, part in paragraph).replace(' ', ''), text.replace(' ', '').replace('\n', ''))

    def test_no_answer_goes_to_the_narrator(self):
        class Silent:
            label = 'silent'

            def ask(self, *args:object)->None:
                return None

        messages = []
        data = LLMReader(Silent(), progress=lambda message, percent: messages.append(message)).read('“Yes,” he said.')
        self.assertEqual(data['segments'], [[('Narrator', '“Yes,” he said.')]])
        self.assertIn('no usable answer', messages[-1])

    def test_sml_of_segments(self):
        data = {"segments": [[('Claire', '— Oui,'), ('Narrator', 'dit-elle.')], [('Narrator', 'Fin.')]], "characters": []}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(generate_sml_output(data, [], str(Path(folder, 'book.txt')), {"Claire": 'claire.wav', "Narrator": 'narrator.wav'}, use_macros=False))
            sml = path.read_text(encoding='utf-8')
        self.assertIn('[voice:claire.wav]— Oui,[/voice]\n[voice:narrator.wav]dit-elle.[/voice]\n', sml)
        self.assertIn('[voice:narrator.wav]Fin.[/voice]', sml)


class LanguageTests(unittest.TestCase):
    def test_text_for_the_tts_keeps_every_script(self):
        for text in ('चाबी कहाँ है?', 'กุญแจอยู่ที่ไหน', '「鍵はどこ？」', '«آن را می‌گذارم.»', '—¿Dónde está?', '„Wo ist er?“'):
            with self.subTest(text=text):
                self.assertEqual(clean_tts_text(text), text)
        self.assertEqual(clean_tts_text('*Yes* ☺ no'), 'Yes no')

    def test_english_voices_complete_a_language_with_few_voices(self):
        library = {"adult": {"female": ['voices/fra/adult/female/a.wav'], "male": []}}
        english = {"adult": {"female": ['voices/eng/adult/female/b.wav'], "male": ['voices/eng/adult/male/c.wav']}}
        characters = [{"normalized_name": name, "inferred_gender": gender, "inferred_age_category": 'adult'} for name, gender in (('Narrator', 'unknown'), ('Claire', 'female'), ('Julien', 'male'))]
        voices = auto_assign_voices(characters, library, fallback_library=english)
        self.assertEqual(voices, {"Narrator": 'voices/fra/adult/female/a.wav', "Claire": 'voices/eng/adult/female/b.wav', "Julien": 'voices/eng/adult/male/c.wav'})

    def test_the_narrator_takes_the_only_voice_of_the_language(self):
        library = {"adult": {"female": [], "male": ['voices/rus/adult/male/a.wav']}}
        english = {"adult": {"female": ['voices/eng/adult/female/b.wav'], "male": ['voices/eng/adult/male/c.wav']}}
        characters = [{"normalized_name": name, "inferred_gender": gender, "inferred_age_category": 'adult'} for name, gender in (('Narrator', 'unknown'), ('Ivan', 'male'))]
        self.assertEqual(auto_assign_voices(characters, library, fallback_library=english), {"Narrator": 'voices/rus/adult/male/a.wav', "Ivan": 'voices/eng/adult/male/c.wav'})

    def test_only_the_languages_that_have_voices(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(voice_languages(folder), [])
            for path in ('voices/abi/adult/male', 'voices/fra/adult/male'):
                Path(folder, path).mkdir(parents=True)
            Path(folder, 'voices/fra/adult/male/one.wav').write_bytes(b'')
            self.assertEqual(voice_languages(folder), ['fra'])

    def test_text_files_that_are_not_utf8(self):
        text = '— Где ключ? — спросила Мария, оглядывая комнату. Никто не ответил, и она подошла к окну. ' * 20
        with tempfile.TemporaryDirectory() as folder:
            for encoding in ('utf-8', 'utf-8-sig', 'utf-16', 'cp1251'):
                with self.subTest(encoding=encoding):
                    path = Path(folder, encoding)
                    path.write_bytes(text.encode(encoding))
                    self.assertEqual(read_book_text(path), text)

    def test_models_are_pinned(self):
        for name, cfg in llm_models.items():
            self.assertRegex(cfg['revision'], '^[0-9a-f]{40}$', name)


if __name__ == '__main__':
    unittest.main()
