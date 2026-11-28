import math
import unittest


class ScalingAndEmergenceTests(unittest.TestCase):
    def test_power_law_halving(self):
        self.assertEqual(2 ** 20, 1048576)
        self.assertAlmostEqual(3.2 * (10 ** 20) ** -0.05, 0.32)
        self.assertAlmostEqual(3.2 * (10 ** 20 * 2 ** 20) ** -0.05, 0.16)
        self.assertAlmostEqual(2 ** (1 / 0.07), 19972.3197, places=3)

    def test_all_or_nothing_metric_emergence(self):
        values = {p: p ** 10 for p in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)}
        for p, rounded in [(0.5, 0.001), (0.6, 0.006), (0.7, 0.028), (0.8, 0.107), (0.9, 0.349), (0.95, 0.599), (0.99, 0.904)]:
            self.assertAlmostEqual(values[p], rounded, places=3)


class DecodingTests(unittest.TestCase):
    def setUp(self):
        self.logits = [3.0, 2.2, 2.0, 1.8, 1.0]

    def softmax(self, temperature):
        scaled = [z / temperature for z in self.logits]
        m = max(scaled)
        weights = [math.exp(z - m) for z in scaled]
        total = sum(weights)
        return [w / total for w in weights]

    def test_temperature_table(self):
        expected = {
            0.1: [1.000, 0.000, 0.000, 0.000, 0.000],
            0.5: [0.691, 0.140, 0.094, 0.063, 0.013],
            1.0: [0.444, 0.199, 0.163, 0.134, 0.060],
            2.0: [0.313, 0.210, 0.190, 0.172, 0.115],
            5.0: [0.242, 0.206, 0.198, 0.191, 0.162],
        }
        for t, row in expected.items():
            for actual, want in zip(self.softmax(t), row):
                self.assertAlmostEqual(actual, want, places=3)

    def test_top_p_examples(self):
        probs = self.softmax(1.0)
        cumulative = []
        total = 0.0
        for p in probs:
            total += p
            cumulative.append(total)
        self.assertEqual([round(x, 3) for x in cumulative], [0.444, 0.643, 0.806, 0.940, 1.000])
        keep_08 = next(i + 1 for i, c in enumerate(cumulative) if c >= 0.8)
        keep_09 = next(i + 1 for i, c in enumerate(cumulative) if c >= 0.9)
        self.assertEqual((keep_08, keep_09), (3, 4))

    def test_cosine_example(self):
        a, b = (1, 2, 2), (2, 1, 1)
        dot = sum(x * y for x, y in zip(a, b))
        self.assertEqual(dot, 6)
        self.assertAlmostEqual(dot / (3 * math.sqrt(6)), 0.81649658)


class ArchitectureTests(unittest.TestCase):
    def test_cross_attention_examples(self):
        states = [(1, 0), (0, 1), (1, 1)]
        for q, expected_w, expected_c in [
            ((1, 0), [0.422, 0.155, 0.422], [0.845, 0.578]),
            ((0, 1), [0.155, 0.422, 0.422], [0.578, 0.845]),
        ]:
            scores = [sum(x * y for x, y in zip(q, h)) for h in states]
            weights = [math.exp(s - max(scores)) for s in scores]
            total = sum(weights)
            weights = [w / total for w in weights]
            context = [sum(w * h[j] for w, h in zip(weights, states)) for j in range(2)]
            for actual, want in zip(weights, expected_w):
                self.assertAlmostEqual(actual, want, places=3)
            for actual, want in zip(context, expected_c):
                self.assertAlmostEqual(actual, want, places=3)

    def test_parameter_accounts(self):
        d, layers, dff, vocab = 768, 12, 3072, 32000
        attn = 4 * d * d + 4 * d
        ffn = 2 * d * dff + dff + d
        embedding = vocab * d
        single = embedding + layers * (attn + ffn)
        double = embedding + layers * (attn + ffn) + layers * (2 * attn + ffn)
        self.assertEqual((attn, ffn, embedding), (2362368, 4722432, 24576000))
        self.assertEqual(single, 109593600)
        self.assertEqual(double, 222959616)
        self.assertEqual(single + embedding, 134169600)

    def test_decode_flop_accounts(self):
        d, layers, dff, vocab, t = 768, 12, 3072, 32000, 1024
        fixed = 2 * layers * (4 * d * d + 2 * d * dff) + 2 * d * vocab
        attention = 4 * layers * t * d
        self.assertEqual(fixed, 219021312)
        self.assertEqual(attention, 37748736)


if __name__ == "__main__":
    unittest.main()
