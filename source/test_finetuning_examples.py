"""Offline regression tests for the teaching examples (no model downloads)."""
import contextlib
import importlib.util
import io
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parent
TOY = SOURCE / 'code' / 'c77.py'
EXPORT = SOURCE / 'code' / '_run' / '7.3_1.py'


def load(path):
    spec = importlib.util.spec_from_file_location('example', path)
    module = importlib.util.module_from_spec(spec)
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(module)
        finally:
            os.chdir(original)
    return module


class FinetuningExamplesTests(unittest.TestCase):
    def test_imports_are_quiet_and_do_not_change_stdout_or_write(self):
        for path in (TOY, EXPORT):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                script = (
                    'import importlib.util,sys; original=sys.stdout; '
                    f's=importlib.util.spec_from_file_location("example", {str(path)!r}); '
                    'm=importlib.util.module_from_spec(s); s.loader.exec_module(m); '
                    'assert sys.stdout is original'
                )
                run = subprocess.run([sys.executable, '-B', '-c', script], cwd=tmp,
                                     capture_output=True, text=True, encoding='utf-8')
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout, '')
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_early_stop_restores_best_validation_weights(self):
        module = load(TOY)
        result = module.train(verbose=False)
        self.assertEqual(result['stop_reason'], 'early_stop')
        self.assertLess(result['best_epoch'], result['epochs'])
        self.assertAlmostEqual(module.ce(*result['validation'], result['weights']),
                               result['best_loss'], places=12)

    def test_epoch_limit_also_restores_best_weights(self):
        module = load(TOY)
        result = module.train(max_epochs=8, patience=100, verbose=False)
        self.assertEqual(result['epochs'], 8)
        self.assertEqual(result['stop_reason'], 'max_epochs')
        self.assertLess(result['best_epoch'], result['epochs'])
        self.assertAlmostEqual(module.ce(*result['validation'], result['weights']),
                               min(row['validation_loss'] for row in result['history']), places=12)

    def test_default_cli_only_previews(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, '-B', str(EXPORT)], cwd=tmp,
                                 capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('教学', run.stdout)
            self.assertNotIn('90%', run.stdout)
            self.assertNotIn('成本最高', run.stdout)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_explicit_export_jsonl_and_refuse_either_existing_file(self):
        module = load(EXPORT)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'new'
            run = subprocess.run([sys.executable, '-B', str(EXPORT), '--output-dir', str(output)],
                                 cwd=tmp, capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(run.returncode, 0, run.stderr)
            sft = [json.loads(line) for line in (output / 'train_sft.jsonl').read_text(encoding='utf-8').splitlines()]
            dpo = [json.loads(line) for line in (output / 'train_dpo.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(sft, module.sft_samples)
            self.assertEqual(dpo, module.dpo_samples)
            self.assertIn('虚构', sft[0]['messages'][0]['content'])
            self.assertIn('虚构', dpo[0]['prompt'])
            self.assertEqual(set(dpo[0]), {'prompt', 'chosen', 'rejected'})
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            with self.assertRaises(FileExistsError):
                module.export_samples(output)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
            for name in ('train_sft.jsonl', 'train_dpo.jsonl'):
                folder = Path(tmp) / name
                folder.mkdir()
                (folder / name).write_bytes(b'keep me')
                with self.assertRaises(FileExistsError):
                    module.export_samples(folder)
                self.assertEqual(list(folder.iterdir()), [folder / name])
                self.assertEqual((folder / name).read_bytes(), b'keep me')


if __name__ == '__main__':
    unittest.main()
