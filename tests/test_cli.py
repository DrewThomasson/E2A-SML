import contextlib
import io
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        # main() sets them for the whole program
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))

    def run_cli(self, root:Path, *args:str)->str:
        output = io.StringIO()
        os.environ['SML_DATA_DIR'] = str(root)
        # without it a test downloads 3 GB of voices
        with patch.object(cli, 'ensure_voice_library'), patch.object(sys, 'argv', ['cli.py', *args]), contextlib.redirect_stdout(output):
            cli.main()
        return output.getvalue()

    def test_a_book_with_the_llm_reader(self):
        data = {
            "book_id": 'livre', "language": 'fra',
            "segments": [[('Claire', '— Oui,'), ('Narrator', 'dit-elle.')]],
            "characters": [{"normalized_name": 'Narrator', "inferred_gender": 'unknown'}, {"normalized_name": 'Claire', "inferred_gender": 'female', "inferred_age_category": 'adult'}],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in ('voices/fra/adult/male/one.wav', 'voices/eng/adult/female/two.wav'):
                (root / path).parent.mkdir(parents=True)
                (root / path).write_bytes(b'')
            book = root / 'livre.txt'
            book.write_text('— Oui, dit-elle.', encoding='utf-8')
            with patch.object(cli, 'run_llm_reader', return_value=data) as reader:
                self.run_cli(root, str(book), '-o', str(root / 'out'), '--llm-model', 'qwen3.5-9b', '--device', 'cpu')
            self.assertEqual(reader.call_args.args[2:4], ('qwen3.5-9b', 'cpu'))
            sml = (root / 'out' / 'livre.e2a.sml.txt').read_text(encoding='utf-8')
        # the only French voice reads the narration, an English one of the right gender is Claire
        self.assertEqual(sml.strip(), '[voice:voices/eng/adult/female/two.wav]— Oui,[/voice]\n[voice:voices/fra/adult/male/one.wav]dit-elle.[/voice]')

    def test_a_booknlp_model_still_means_booknlp(self):
        for args, expected in (([], ('llm', 'modern')), (['--model', 'big'], ('booknlp', 'big')), (['--reader', 'booknlp'], ('booknlp', 'modern'))):
            with self.subTest(args=args), patch.object(cli, '_run_headless') as run:
                self.run_cli(Path('data'), 'book.txt', *args)
                self.assertEqual((run.call_args.args[0].reader, run.call_args.args[0].model), expected)


if __name__ == '__main__':
    unittest.main()
