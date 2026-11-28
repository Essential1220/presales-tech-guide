"""4.15 教学计费回归：只运行实际脚本，使用标准库且不请求外部服务。"""
import contextlib
import io
from pathlib import Path
import runpy
import unittest


CODE = Path(__file__).resolve().parent / 'code'


class TokenPricingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scripts = {}
        cls.outputs = {}
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415b_route', 'c415_variants'):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cls.scripts[name] = runpy.run_path(str(CODE / (name + '.py')), run_name='__main__')
            cls.outputs[name] = output.getvalue()

    def test_zero_turns_cost_zero_for_all_strategies_and_counterexamples(self):
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415_variants'):
            module = self.scripts[name]
            recent = '只留最近' if name == 'c415_variants' else '只留最近 4 轮'
            for strategy in ('全量重发', recent, '旧轮摘要压缩'):
                for hit in (0.0, 0.5, 1.0):
                    with self.subTest(script=name, strategy=strategy, hit=hit):
                        self.assertEqual(module['cost_multiturn'](0, strategy, hit), 0)
        variants = self.scripts['c415_variants']
        for mode in ('none', 'right', 'bug'):
            with self.subTest(mode=mode):
                self.assertEqual(variants['cost_cache_bug'](0, mode=mode), 0)
        self.assertEqual(variants['cost_hist_bug'](0), 0)

    def test_one_turn_costs_0044_yuan(self):
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415_variants'):
            with self.subTest(script=name):
                self.assertAlmostEqual(self.scripts[name]['cost_multiturn'](1, '全量重发'), 0.0044)

    def test_full_history_matches_exact_triangular_formula(self):
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415_variants'):
            for turns in (0, 1, 5, 20, 40, 100):
                input_tokens = turns * (900 + 500) + 700 * turns * (turns - 1) // 2
                expected = input_tokens * 2e-6 + turns * 200 * 8e-6
                with self.subTest(script=name, turns=turns):
                    self.assertAlmostEqual(self.scripts[name]['cost_multiturn'](turns, '全量重发'), expected)

    def test_cached_input_split_equals_subtracting_saved_fraction(self):
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415_variants'):
            for turns in (0, 1, 5, 20, 40):
                for hit in (0.0, 0.25, 1.0):
                    total = turns * 1400 + 700 * turns * (turns - 1) // 2
                    cached = turns * 900 * hit
                    split = ((total - cached) + cached * 0.2) * 2e-6 + turns * 200 * 8e-6
                    subtract = (total - cached * 0.8) * 2e-6 + turns * 200 * 8e-6
                    with self.subTest(script=name, turns=turns, hit=hit):
                        self.assertAlmostEqual(split, subtract)
                        self.assertAlmostEqual(self.scripts[name]['cost_multiturn'](turns, '全量重发', hit), split)

    def test_forty_turns_and_strategies_agree_across_actual_scripts(self):
        # 最近四轮历史和：700 * (0+1+2+3+4*36)；摘要旧轮和：1+...+37。
        expected = {
            '全量重发': (40 * 1400 + 700 * 780) * 2e-6 + 40 * 200 * 8e-6,
            '只留最近 4 轮': (40 * 1400 + 700 * 150) * 2e-6 + 40 * 200 * 8e-6,
            '旧轮摘要压缩': (40 * 1400 + 700 * 77 + 0.15 * 700 * 703) * 2e-6 + 40 * 200 * 8e-6,
        }
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415_variants'):
            for strategy, cost in expected.items():
                actual_strategy = '只留最近' if name == 'c415_variants' and strategy == '只留最近 4 轮' else strategy
                with self.subTest(script=name, strategy=strategy):
                    self.assertAlmostEqual(self.scripts[name]['cost_multiturn'](40, actual_strategy), cost)
        variants = self.scripts['c415_variants']
        for turns in (1, 20, 40):
            self.assertAlmostEqual(variants['cost_cache_bug'](turns, mode='none'), variants['cost_multiturn'](turns))
            self.assertAlmostEqual(variants['cost_cache_bug'](turns), variants['cost_multiturn'](turns, cache_hit=1))
            self.assertAlmostEqual(variants['cost_cache_bug'](turns, mode='bug') - variants['cost_cache_bug'](turns), turns * 900 * 0.6 * 2e-6)
            self.assertAlmostEqual(variants['cost_multiturn'](turns) - variants['cost_hist_bug'](turns), 200 * turns * (turns - 1) / 2 * 2e-6)

    def test_cli_output_saving_is_481_percent_not_44(self):
        for name in ('c415a_multiturn', 'c415a_pricing'):
            with self.subTest(script=name):
                self.assertIn('48.1%', self.outputs[name])
                self.assertNotIn('成本降 44%', self.outputs[name])

    def test_cli_discloses_teaching_assumptions_and_unpriced_work(self):
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415b_route', 'c415_variants'):
            with self.subTest(script=name):
                self.assertIn('教学', self.outputs[name])
                self.assertIn('假设', self.outputs[name])
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415_variants'):
            with self.subTest(script=name):
                self.assertIn('不含摘要生成费', self.outputs[name])
                self.assertIn('不是实际', self.outputs[name])
        for name in ('c415a_pricing', 'c415b_route'):
            with self.subTest(script=name):
                self.assertIn('每个请求只计一个模型分支', self.outputs[name])
                self.assertIn('验证器', self.outputs[name])
                self.assertIn('未计', self.outputs[name])
                self.assertIn('完成期限依服务', self.outputs[name])
        self.assertIn('命中部分单独乘 0.2 是正确计价', self.outputs['c415_variants'])
        self.assertIn('1.25360', self.outputs['c415_variants'])
        self.assertIn('0.30480', self.outputs['c415_variants'])

    def test_document_preserves_anchors_and_uses_offline_results(self):
        document = (CODE.parent / 'md' / '4' / '4.15.md').read_text(encoding='utf-8')
        for anchor in ('415-token计价与成本优化', 'd415-rules', 'd415-code1', 'd415-code2',
                       'd415-hidden', 'd415-order', 'd415-honest', 'recap-415'):
            with self.subTest(anchor=anchor):
                self.assertEqual(document.count('{#' + anchor + '}'), 1)
        for excluded_source in ('谦行', 'yuque.com/qx2io', 'qianxing'):
            with self.subTest(excluded_source=excluded_source):
                self.assertNotIn(excluded_source, document.lower())
        self.assertNotIn('```', document)
        for name in ('c415a_multiturn', 'c415a_pricing', 'c415b_route', 'c415_variants'):
            with self.subTest(script=name):
                relative = 'source/code/' + name + '.py'
                self.assertIn('](' + relative + ')', document)
                self.assertTrue((CODE.parent.parent / relative).is_file(), relative)
                self.assertIn('python ' + relative, document)
        for number in ('0.0044', '0.35400', '1.26800', '0.38600', '0.43143', '48.1%'):
            with self.subTest(number=number):
                self.assertIn(number, document)

    def test_document_states_cache_billing_and_quality_boundaries(self):
        document = (CODE.parent / 'md' / '4' / '4.15.md').read_text(encoding='utf-8')
        for incorrect in ('代码实测：', 'API 是无状态的', 'Batch 是白捡的一半',
                          '零风险、立刻见效', '根本做不到的结论'):
            with self.subTest(incorrect=incorrect):
                self.assertNotIn(incorrect, document)
        for boundary in ('不是 API 实测', '不含摘要生成费', '冷启动',
                         '验证器', '每个请求只计一个模型分支', 'JSON 不保证更短'):
            with self.subTest(boundary=boundary):
                self.assertIn(boundary, document)
        for result in ('1.21040', '1.25360', '0.30480', '0.95600', '30.9%', '3.43x'):
            with self.subTest(result=result):
                self.assertIn(result, document)

    def test_route_is_one_branch_per_request_and_li_unit_is_correct(self):
        for name in ('c415a_pricing', 'c415b_route'):
            module = self.scripts[name]
            with self.subTest(script=name):
                self.assertAlmostEqual(module['per_f'], 0.0058)
                self.assertAlmostEqual(module['per_l'], 0.00145)
                self.assertAlmostEqual(module['all_flag'], 5800)
                self.assertAlmostEqual(module['routed'], 2320)
                self.assertIn('5.80 厘', self.outputs[name])
                self.assertNotIn('升旗舰', self.outputs[name])


if __name__ == '__main__':
    unittest.main()
