"""Numerical regressions against the actual chapter 4.4 command-line scripts."""
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / 'source' / 'code'


class KVCalculationCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = {}
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        for script in ('_run/4.4_5.py', '_run/4.4_6.py', '_run/4.4_7.py', 'c44_variants.py'):
            result = subprocess.run(
                [sys.executable, '-B', str(CODE / script)],
                cwd=ROOT, env=env, capture_output=True, text=True,
                encoding='utf-8', check=True, timeout=15,
            )
            if result.stderr:
                raise AssertionError(result.stderr)
            cls.outputs[script] = result.stdout

    def section(self, letter):
        output = self.outputs['c44_variants.py']
        return output.split(f'=== {letter} ', 1)[1].split('\n=== ', 1)[0]

    def test_slot_scheduling_and_paging_match_fixed_jobs(self):
        output = self.outputs['_run/4.4_6.py']
        self.assertIn('静态批处理: 总耗时 700 步', output)
        self.assertIn('连续批处理: 总耗时 450 步', output)
        self.assertIn('提速 1.56 倍', output)
        self.assertIn('占 16384 槽位用 1120', output)
        self.assertIn('占 1168 槽位', output)

    def test_ttft_counts_only_inter_token_intervals(self):
        rows = re.findall(
            r'提示 (\d+) token 生成 (\d+) token → 总时长 ([\d.]+)s',
            self.outputs['_run/4.4_5.py'],
        )
        totals = {(int(prompt), int(count)): float(total)
                  for prompt, count, total in rows}
        for key, expected in (((1000, 500), 11.98), ((200, 50), 1.48),
                              ((8000, 1000), 25.98)):
            with self.subTest(prompt_and_output=key):
                self.assertAlmostEqual(totals[key], expected, places=2)

    def test_one_output_token_has_no_tpot_interval(self):
        output = self.outputs['_run/4.4_5.py']
        row = re.search(r'生成 1 token → 总时长 ([\d.]+)s（首字 ([\d.]+)s \+ (\d+)×20ms）', output)
        self.assertIsNotNone(row, 'CLI must demonstrate the single-token boundary')
        self.assertAlmostEqual(float(row[1]), float(row[2]), places=2)
        self.assertEqual(int(row[3]), 0)

    def test_gqa_halves_64_mib_baseline(self):
        rows = re.findall(r':\s*([\d.]+) MiB', self.outputs['_run/4.4_7.py'])
        self.assertEqual([float(value) for value in rows[:2]], [64, 32])

    def test_int8_halves_gqa_payload_again(self):
        output = self.outputs['_run/4.4_7.py']
        match = re.search(r'\+ INT8\s*:\s*([\d.]+) MiB', output)
        self.assertIsNotNone(match)
        self.assertEqual(float(match[1]), 16)
        self.assertIn('共 1/4', output)

    def test_prompt_cache_totals_exclude_first_token_interval(self):
        rows = re.findall(r'TTFT ([\d.]+)s → 总时长 ([\d.]+)s', self.section('F'))
        self.assertEqual([(float(ttft), float(total)) for ttft, total in rows],
                         [(6.0, 25.98), (1.2, 21.18)])

    def test_gqa_keeps_eight_query_heads_and_attention_flops(self):
        section = self.section('G')
        self.assertRegex(section, r'Q 头固定\s*8')
        rows = re.findall(r'KV 头 (\d+):.*?QK\+AV FLOPs\s*([\d,]+)', section)
        self.assertEqual([(int(heads), int(flops.replace(',', '')))
                          for heads, flops in rows],
                         [(8, 67108864), (4, 67108864), (1, 67108864)])

    def test_gqa_payload_and_intensity_with_fixed_queries(self):
        rows = re.findall(
            r'KV 头 (\d+): 搬运\s*([\d.]+) MiB｜强度\s*([\d.]+) FLOP/字节',
            self.section('G'),
        )
        self.assertEqual([(int(heads), float(mib), float(intensity))
                          for heads, mib, intensity in rows],
                         [(8, 64, 1), (4, 32, 2), (1, 8, 8)])

    def test_kv_capacity_uses_structural_assumptions_and_gib(self):
        section = self.section('A')
        self.assertNotIn('Llama', section)
        rows = re.findall(r'1K→([\d.]+) GiB｜32K→([\d.]+) GiB｜128K→([\d.]+) GiB', section)
        self.assertEqual([[float(value) for value in row] for row in rows],
                         [[0.06, 2, 8], [0.12, 4, 16], [0.31, 10, 40]])


if __name__ == '__main__':
    unittest.main()
