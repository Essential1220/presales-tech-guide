"""CLI 数值与教学结论边界回归；从项目根运行脚本。"""
import ast
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'source' / 'code'


class CalculationClaimsTests(unittest.TestCase):
    def run_script(self, name):
        result = subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', str(CODE / name)],
            cwd=ROOT, timeout=30, capture_output=True, text=True,
            encoding='utf-8',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_architecture_shared_table_and_cross_attention(self):
        out = self.run_script('_run/4.5_1.py')
        self.assertIn('共享词表参数: 24576000', out)
        self.assertIn('单塔参数: 109593600', out)
        self.assertIn('双塔参数（含交叉注意力）: 222959616', out)
        self.assertIn('不复现 BERT/T5 型号', out)

    def test_decode_flops_separate_context_and_one_time_encoder(self):
        out = self.run_script('_run/4.5_1.py')
        self.assertIn('层内投影/FFN与词表输出: 0.219021 GFLOP/步', out)
        self.assertIn('t=1: 注意力 0.000037 GFLOP/步；合计 0.219058', out)
        self.assertIn('t=1024: 注意力 0.037749 GFLOP/步；合计 0.256770', out)
        self.assertIn('源端编码与交叉 K/V 投影只在请求开始计算', out)
        self.assertNotIn('生成 1 token ≈ 2×', out)

    def test_kv_counts_both_projections_and_matching_storage(self):
        out = self.run_script('_run/4.4_1.py')
        self.assertIn('不缓存 K/V 投影 MAC: 1720320', out)
        self.assertIn('缓存 K/V 投影 MAC: 163840', out)
        self.assertIn('投影工作量比: 10.5', out)
        self.assertIn('2 张 20×64 表，FP16 载荷 5120 字节', out)
        self.assertIn('不是完整生成加速比', out)

    def test_roofline_weight_read_is_only_an_ideal_bound(self):
        out = self.run_script('_run/4.4_4.py')
        self.assertIn('67 MFLOP 配 64 MiB', out)
        self.assertIn('1 FLOP/字节', out)
        self.assertIn('仅权重搬运理想下界 7 ms', out)
        self.assertIn('不是实测吞吐', out)
        self.assertNotIn('单流上限', out)

    def test_scaling_grid_and_small_multiplier_remain_readable(self):
        out = self.run_script('_run/4.11_1.py')
        self.assertRegex(out, r'1e\+20\s+3\.98e\+09\s+4\.19e\+09\s+1\.05')
        self.assertRegex(out, r'1e\+23\s+1\.26e\+11\s+1\.32e\+11\s+1\.05')
        self.assertRegex(out, r'最优的\s+0\.0001 倍')
        self.assertNotRegex(out, r'最优的\s+0\.00 倍')
        self.assertIn('L = 1.8235', out)
        self.assertIn('不是任何论文的拟合值',
                      (CODE / '_run/4.11_1.py').read_text(encoding='utf-8'))

    def test_gradient_variants_use_initialization_not_contraction_labels(self):
        out = self.run_script('c39_variants.py')
        self.assertIn('不是完整 LSTM', out)
        self.assertIn('scale=0.8', out)
        self.assertNotIn('W收缩', out)
        self.assertNotIn('W放大', out)
        self.assertIn('198.7009', out)

    def test_tiny_temperature_separates_overflow_and_stable_distribution(self):
        out = self.run_script('c43_variants.py')
        self.assertIn('故意未稳定化', out)
        self.assertIn('稳定 softmax: [1.0, 0.0, 0.0, 0.0, 0.0]', out)
        self.assertIn('有限且归一: True', out)
        self.assertNotIn('不报错的极限', out)

    def test_rope_comparison_fixes_content_vectors_and_parameter_scope(self):
        out = self.run_script('c314_rope.py')
        self.assertIn('固定 q/k', out)
        self.assertEqual(out.count('0.562224'), 3)
        self.assertNotIn('权重共享省下: 336192', out)

    def test_matrix_timing_does_not_claim_a_generation_benchmark(self):
        out = self.run_script('_run/4.4_3.py')
        self.assertIn('不是实际 prefill/decode 基准', out)
        self.assertIn('重复单行矩阵乘', out)
        self.assertNotIn('倍', out)

    def test_histogram_split_scan_matches_candidate_counts_and_gain(self):
        out = self.run_script('_run/2.15_8.py')
        self.assertIn("候选点 199,999 个，最佳阈值 2.1514，gain=23.5999", out)
        self.assertIn("候选点 255 个（256 桶），最佳阈值 2.1741，gain=20.6741", out)
        self.assertIn("16 桶：gain=10.16806", out)
        self.assertIn("1024 桶：gain=22.47042", out)

    def test_loss_halving(self):
        out = self.run_script('_run/4.1_1.py')
        self.assertIn('1048576 倍', out)
        self.assertIn('真值 0.3200', out)
        self.assertIn('0.1600 ≈ 原损失 0.3200 的一半', out)
        self.assertNotIn('0.1600 的一半', out)

    def test_source_sampling_is_not_model_ability(self):
        out = self.run_script('_run/4.11_3.py')
        for text in ('总 200B token', '行业专业 该来源未采样',
                     '行业专业 20B→3.80', '不代表其他来源无同类知识',
                     'None 非模型能力预测', '本脚本不计算加权总损失或真实领域能力'):
            self.assertIn(text, out)
        for text in ('完全不会', '模型等于没学过', '加权总损失几乎不动'):
            self.assertNotIn(text, out)

    def test_independent_all_steps_table(self):
        out = self.run_script('_run/4.12_1.py')
        self.assertIn('各步独立', out)
        self.assertIn('全步骤正确率', out)
        self.assertIn('不等同于真实端到端正确率', out)
        self.assertRegex(out, r'32\s+0\.001\s+0\.034\s+0\.194\s+0\.524')

    def test_thinking_budget_costs_and_boundary(self):
        out = self.run_script('_run/4.12_2.py')
        for text in ('各步独立', '全步骤正确率', '不等同于真实端到端正确率'):
            self.assertIn(text, out)
        self.assertRegex(out, r'0\s+0\.900\s+0\.430\s+600\s+1\.0x')
        self.assertRegex(out, r'12,000\s+0\.979\s+0\.841\s+12,600\s+21\.0x\s+\+0\.012')

    def test_voting_conclusions_and_duplicate(self):
        out = self.run_script('_run/4.12_3.py')
        for text in ('所测预算区间边际收益小', '独立任务评测', '输出/停止约束',
                     '单次正确率', '相关性评估', '各步独立', '全步骤正确率',
                     'k = 1 次，正确率 0.841', 'k = 11 次，正确率 0.827'):
            self.assertIn(text, out)
        self.assertNotIn('只能花钱', out)
        self.assertNotIn('说明这个模型不会', out)
        tree = ast.parse((CODE / '_run/4.12_3.py').read_text(encoding='utf-8'))
        self.assertEqual(sum(isinstance(n, ast.FunctionDef) and n.name == 'vote'
                             for n in ast.walk(tree)), 1)

    def test_variants_assumptions_and_invalid_probability_demo(self):
        out = self.run_script('c412_variants.py')
        for text in ('各步独立', '全步骤正确率', '不等同于真实端到端正确率',
                     '0.900 0.810 0.656 0.430 0.185 0.034',
                     '故意保留的无效概率演示', '不是有效正确率', 'q=1.0285',
                     'q=1.1463', '最终答案对='):
            self.assertIn(text, out)
        self.assertNotRegex(out, r'(?<!真实)端到端=')

    def test_capacity_underestimate_and_money(self):
        out = self.run_script('c49_variants.py')
        for text in ('12,960,000 请求', '2,304,000 请求', '低估为原容量的 1/5.625',
                     '正确 0.00616 元 = 6.16 厘', '3,080 元', '30,800 元',
                     '3,080,000 元', '30,800,000 元'):
            self.assertIn(text, out)
        self.assertNotIn('虚高', out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
