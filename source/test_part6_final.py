"""第六篇：分块边界、融合名次和新增讲解的回归检查。"""
import unittest

from test_part6 import load


class WindowContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load("d6_chunking.py")

    def test_windows_stop_at_first_complete_coverage(self):
        for length in (0, 1, 24, 31, 32, 33, 48, 56, 57, 80, 81, 96, 104, 105):
            with self.subTest(length=length):
                text = "x" * length
                chunks = self.m.fixed_chunks(text, 32, 8)
                expected = []
                start = 0
                while start < length:
                    expected.append((start, min(start + 32, length)))
                    if start + 32 >= length:
                        break
                    start += 24
                self.assertEqual([(c.start, c.end) for c in chunks], expected)
                self.assertEqual(len(chunks), self.m.chunk_count(length, 32, 24))
                count, lengths, stored, repeated = self.m.storage_account(length, 32, 8)
                self.assertEqual(count, len(expected))
                self.assertEqual(lengths, [end - begin for begin, end in expected])
                self.assertEqual(stored, sum(lengths))
                self.assertEqual(repeated, stored - length)

    def test_exactly_one_full_window_has_no_redundant_tail(self):
        chunks = self.m.fixed_chunks("x" * 32, 32, 8)
        self.assertEqual([(c.start, c.end) for c in chunks], [(0, 32)])

    def test_exact_final_boundary_does_not_add_overlap_only_chunk(self):
        chunks = self.m.fixed_chunks("x" * 56, 32, 8)
        self.assertEqual([(c.start, c.end) for c in chunks], [(0, 32), (24, 56)])


class FusionRankTests(unittest.TestCase):
    def test_duplicate_does_not_promote_later_original_rank(self):
        m = load("d6_retrieval.py")
        scores = m.rrf_simple(["A", "A", "B"], [], 60)
        self.assertAlmostEqual(scores["A"], 1 / 61)
        self.assertAlmostEqual(scores["B"], 1 / 63)


class IndependentBudgetTests(unittest.TestCase):
    def test_ivf_scan_and_pq_body_size(self):
        self.assertEqual(1_000_000 // 1_000 * 10, 10_000)
        self.assertEqual(128 * 4, 512)
        self.assertEqual(16 * 1, 16)
        self.assertEqual(512 // 16, 32)

    def test_claim_and_citation_denominators_differ(self):
        supported_claims = {"C1", "C2", "C3"}
        claims = {"C1", "C2", "C3", "C4"}
        links = [("C1", True), ("C1", True), ("C2", True), ("C4", False)]
        self.assertEqual(len(supported_claims) / len(claims), .75)
        self.assertEqual(sum(ok for _, ok in links) / len(links), .75)
        covered = {claim for claim, ok in links if ok}
        self.assertEqual(len(covered) / len(claims), .5)

    def test_global_query_accounts_for_both_stages(self):
        reports = [600] * 4
        self.assertEqual(sum(reports), 2400)
        batches = [sum(reports[:2]), sum(reports[2:])]
        map_input = sum(size + 100 for size in batches)
        map_output = 200 * len(batches)
        reduce_input = map_output + 100
        self.assertEqual(map_input + reduce_input, 3100)
        self.assertEqual(map_output + 200, 600)
        self.assertEqual(300 // 200, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
