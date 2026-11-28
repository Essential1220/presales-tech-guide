import contextlib
import io
from pathlib import Path
import runpy
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]


class ImbalanceExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.outputs = {}, {}
        for name in ('c29_variants.py', 'c29_fix.py'):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cls.states[name] = runpy.run_path(str(ROOT / 'source/code' / name))
            cls.outputs[name] = output.getvalue()

    def test_training_demo_does_not_claim_a_test_set_or_balanced_resampling(self):
        text = self.outputs['c29_variants.py']
        self.assertIn('仅在训练数据上评分', text)
        self.assertIn('正例额外复制两份', text)
        self.assertNotIn('测试集上', text)
        self.assertNotIn('过采样正例到1:1', text)
        self.assertIn('全等分数的 AP 等于正例占比', text)
        self.assertNotIn('ROC 虚高', text)

    def test_resampling_labels_and_ap_reference_are_exact(self):
        state = self.states['c29_fix.py']
        positives = int(state['ytr'].sum())
        negatives = len(state['ytr']) - positives
        self.assertEqual((positives * 2, negatives), (60, 2970))
        self.assertEqual((positives * 31, negatives), (930, 2970))
        self.assertIn('1:49.5', self.outputs['c29_fix.py'])
        self.assertIn('约 1:3.19', self.outputs['c29_fix.py'])
        self.assertNotIn('过采样正例到 1:1', self.outputs['c29_fix.py'])
        self.assertNotIn('乱猜基线 AP', self.outputs['c29_variants.py'])

    def test_handwritten_auc_and_ap_match_tied_score_groups(self):
        state = self.states['c29_variants.py']
        y = np.array([1, 0, 1, 0])
        for score in (np.ones(4), np.array([1., 1., 0., 0.]),
                      np.array([2., 1., 1., 0.])):
            for order in (np.arange(4), np.array([3, 2, 1, 0])):
                with self.subTest(score=score.tolist(), order=order.tolist()):
                    yy, ss = y[order], score[order]
                    self.assertAlmostEqual(state['roc_auc'](yy, ss), roc_auc_score(yy, ss))
                    self.assertAlmostEqual(state['avg_precision'](yy, ss),
                                           average_precision_score(yy, ss))

    def test_synthetic_scores_match_metrics_and_four_cells(self):
        state = self.states['c29_variants.py']
        self.assertEqual(state['conf'](state['y'], state['pred_b']), (8, 20, 2, 970))
        self.assertAlmostEqual(state['roc_auc'](state['y'], state['score']),
                               0.8881818181818182)
        self.assertAlmostEqual(state['avg_precision'](state['y'], state['score']),
                               average_precision_score(state['y'], state['score']))

    def test_held_out_data_are_separate_and_threshold_scan_is_exploratory(self):
        state = self.states['c29_fix.py']
        self.assertEqual((len(state['Xtr']), len(state['Xte'])), (3000, 1000))
        self.assertEqual((int(state['ytr'].sum()), int(state['yte'].sum())), (30, 10))
        train_rows = {tuple(row) for row in state['Xtr']}
        self.assertFalse(any(tuple(row) in train_rows for row in state['Xte']))
        self.assertIn('仅为留出集探索，不是独立验收分数', self.outputs['c29_fix.py'])
        self.assertIn('候选阈值中', self.outputs['c29_fix.py'])


if __name__ == '__main__':
    unittest.main()
