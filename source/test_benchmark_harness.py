"""Independent offline oracles for benchmark statistics and Harness recovery."""
import importlib.util
import json
import math
from itertools import combinations
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("benchmark_harness_lab", SOURCE / "code/11/benchmark_harness_lab.py")
lab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lab)


class PerformanceTests(unittest.TestCase):
    def test_open_arrivals_reveal_queue_growth(self):
        rows = lab.queue_trace([0, 50, 100, 150], service_ms=100, workers=1)
        self.assertEqual([row["latency_ms"] for row in rows], [100, 150, 200, 250])
        self.assertEqual([row["start_ms"] for row in rows], [0, 100, 200, 300])
        self.assertEqual(rows[-1]["end_ms"], 400)

    def test_serial_closed_loop_hides_offered_overload(self):
        rows = lab.queue_trace([0, 100, 200, 300], service_ms=100, workers=1)
        self.assertEqual([row["latency_ms"] for row in rows], [100] * 4)

    def test_parallel_slots_and_invalid_load(self):
        self.assertEqual([r["latency_ms"] for r in lab.queue_trace([0, 50, 100, 150], 100, 2)], [100] * 4)
        for arrivals, duration, workers in (([1, 0], 100, 1), ([0, math.nan], 100, 1),
                                             ([0], 0, 1), ([0], 100, True)):
            with self.subTest(arrivals=arrivals), self.assertRaises(ValueError):
                lab.queue_trace(arrivals, duration, workers)

    def test_nearest_rank_is_declared_not_interpolated(self):
        data = list(range(1, 21))
        self.assertEqual(lab.nearest_rank(data, .5), 10)
        self.assertEqual(lab.nearest_rank(data, .95), 19)
        self.assertEqual(lab.nearest_rank(data, .99), 20)
        self.assertIsNone(lab.nearest_rank([], .95))
        for values, quantile in (([math.inf], .5), ([1], 0), ([1], 1.1)):
            with self.assertRaises(ValueError):
                lab.nearest_rank(values, quantile)

    def test_stream_clock_queue_and_finish_marker(self):
        got = lab.stream_metrics(0, 50, [150, 170, 350], 360)
        self.assertEqual(got, {"client_queue_ms": 50, "ttft_ms": 100,
                               "scheduled_ttft_ms": 150, "tpot_ms": 100,
                               "itl_ms": [20, 180], "e2e_ms": 310})
        self.assertIsNone(lab.stream_metrics(0, 0, [100], 110)["tpot_ms"])
        for times in ([2, 1], [], [math.nan], [-1]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                lab.stream_metrics(0, 0, times, 10)
        with self.assertRaises(ValueError):
            lab.stream_metrics(2, 1, [3], 4)

    def test_every_terminal_attempt_is_in_denominator(self):
        rows = lab.example_attempts()
        report = lab.summarize_attempts(rows, 1000, 150, 50)
        self.assertEqual(report["attempts"], 6)
        self.assertEqual(report["successes"], 3)
        self.assertEqual(report["unsuccessful_rate"], .5)
        self.assertEqual(report["goodput_rps"], 2)
        self.assertEqual(report["successful_output_tokens_per_second"], 7)
        self.assertEqual(report["ttft_p95_ms"], 200)
        self.assertEqual(report["statuses"]["cancelled"], 1)

    def test_empty_and_duplicate_or_nonterminal_records(self):
        empty = lab.summarize_attempts([], 1000, 150, 50)
        self.assertIsNone(empty["unsuccessful_rate"])
        self.assertEqual(empty["goodput_rps"], 0)
        row = lab.example_attempts()[0]
        for rows in ([row, row], [{**row, "status": "pending"}],
                     [{**row, "output_tokens": True}], [{**row, "ttft_ms": math.nan}]):
            with self.assertRaises(ValueError):
                lab.summarize_attempts(rows, 1000, 150, 50)


class AgentStatisticsTests(unittest.TestCase):
    def test_pass_at_k_uses_combinations(self):
        self.assertEqual(lab.pass_at_k(5, 2, 2), .7)
        self.assertEqual(lab.pass_at_k(5, 0, 3), 0)
        self.assertEqual(lab.pass_at_k(5, 5, 3), 1)
        self.assertAlmostEqual(lab.all_k(5, 2, 2), .1)
        self.assertEqual(lab.all_k(5, 0, 2), 0)
        for args in ((2, 1, 3), (2, 3, 1), (True, 1, 1), (0, 0, 0)):
            with self.assertRaises(ValueError):
                lab.pass_at_k(*args)

    def test_combinations_match_exhaustive_subset_enumeration(self):
        for n in range(1, 8):
            for c in range(n + 1):
                flags = [True] * c + [False] * (n - c)
                for k in range(1, n + 1):
                    samples = list(combinations(flags, k))
                    self.assertAlmostEqual(lab.pass_at_k(n, c, k), sum(any(s) for s in samples) / len(samples))
                    self.assertAlmostEqual(lab.all_k(n, c, k), sum(all(s) for s in samples) / len(samples))

    def test_task_average_does_not_equal_power_of_average(self):
        any_success = (lab.pass_at_k(5, 5, 2) + lab.pass_at_k(5, 0, 2)) / 2
        all_success = (lab.all_k(5, 5, 2) + lab.all_k(5, 0, 2)) / 2
        self.assertEqual((any_success, all_success), (.5, .5))
        self.assertNotEqual(all_success, .5 ** 2)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"task": "travel-v1", "graph": "g1", "prompt": "p1", "tools": "t1"}
        self.initial = lab.new_snapshot(self.manifest)

    def test_checkpoint_roundtrip_preserves_spent_budget(self):
        state = lab.reserve_attempt(self.initial, "read-1", 30, 3, 100, 1, 10)
        state = lab.record_observation(state, "read-1", {"policy": "600"})
        restored = lab.restore(json.dumps(state), self.manifest)
        self.assertEqual(restored, state)
        self.assertEqual(restored["spent_units"], 30)
        self.assertEqual(self.initial["attempts"], 0)

    def test_replay_never_invokes_a_tool_and_cannot_mutate_journal(self):
        state = lab.reserve_attempt(self.initial, "read-1", 30, 3, 100, 1, 10)
        state = lab.record_observation(state, "read-1", {"policy": "600"})
        observed = lab.replay_observations(state)
        observed[0]["policy"] = "forged"
        self.assertEqual(lab.replay_observations(state), [{"policy": "600"}])

    def test_pending_operation_requires_reconciliation_before_new_dispatch(self):
        pending = lab.reserve_attempt(self.initial, "write-1", 30, 3, 100, 1, 10)
        restored = lab.restore(json.dumps(pending), self.manifest)
        with self.assertRaises(ValueError):
            lab.reserve_attempt(restored, "write-2", 30, 3, 100, 2, 10)
        with self.assertRaises(ValueError):
            lab.record_observation(restored, "other", {})

    def test_resume_does_not_reset_deadline_or_attempt_limits(self):
        state = self.initial
        for i in range(3):
            state = lab.reserve_attempt(state, f"read-{i}", 30, 3, 100, i, 10)
            state = lab.record_observation(state, f"read-{i}", {})
        state = lab.restore(json.dumps(state), self.manifest)
        for kwargs in ({"now": 3, "deadline": 10}, {"now": 10, "deadline": 10}):
            with self.assertRaises(ValueError):
                lab.reserve_attempt(state, "fourth", 1, 3, 100, **kwargs)
        with self.assertRaises(ValueError):
            lab.reserve_attempt(self.initial, "late", 1, 3, 100, 10, 10)

    def test_restored_deadline_expires_with_attempts_and_cost_remaining(self):
        state = lab.record_observation(lab.reserve_attempt(self.initial, "first", 30, 3, 100, 1, 10), "first", {})
        state = lab.restore(json.dumps(state), self.manifest)
        self.assertEqual((state["attempts"], state["spent_units"]), (1, 30))
        self.assertEqual(lab.reserve_attempt(state, "second", 1, 3, 100, 9, 10)["attempts"], 2)
        with self.assertRaises(ValueError):
            lab.reserve_attempt(state, "second", 1, 3, 100, 10, 10)

    def test_cost_budget_and_reused_call_id_fail_closed(self):
        with self.assertRaises(ValueError):
            lab.reserve_attempt(self.initial, "too-much", 101, 3, 100, 1, 10)
        state = lab.record_observation(lab.reserve_attempt(self.initial, "same", 10, 3, 100, 1, 10), "same", {})
        with self.assertRaises(ValueError):
            lab.reserve_attempt(state, "same", 10, 3, 100, 2, 10)

    def test_resume_cannot_expand_original_budget_policy(self):
        state = lab.record_observation(lab.reserve_attempt(self.initial, "a", 10, 3, 100, 1, 10), "a", {})
        for attempts, units, deadline in ((4, 100, 10), (3, 101, 10), (3, 100, 11)):
            with self.assertRaises(ValueError):
                lab.reserve_attempt(state, "b", 1, attempts, units, 2, deadline)

    def test_version_or_journal_mismatch_is_not_silently_replayed(self):
        state = lab.record_observation(lab.reserve_attempt(self.initial, "a", 10, 3, 100, 1, 10), "a", {})
        variants = [{**state, "schema": 99}, {**state, "attempts": 0},
                    {**state, "spent_units": 0}, {**state, "manifest": {**self.manifest, "tools": "t2"}}]
        for value in variants:
            with self.subTest(value=value), self.assertRaises(ValueError):
                lab.restore(json.dumps(value), self.manifest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
