import importlib.util
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


SCRIPT = Path(__file__).parent / "code" / "11" / "11.7_checkpoint_retry.py"


def load_script():
    spec = importlib.util.spec_from_file_location("checkpoint_retry", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CheckpointRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.demo = load_script()
        self.demo.prepare(self.root)

    def checkpoint(self):
        with closing(sqlite3.connect(self.root / "checkpoint.sqlite")) as db:
            return db.execute(
                "SELECT job_id, operation_key, title, status, ticket_id FROM jobs"
            ).fetchone()

    def tickets(self):
        with closing(sqlite3.connect(self.root / "service.sqlite")) as db:
            return db.execute(
                "SELECT id, request_key, title FROM tickets ORDER BY id"
            ).fetchall()

    def test_normal_completion_and_repeated_resume_create_one_ticket(self):
        initial = self.checkpoint()
        self.assertEqual(initial[0], "job-11.7")
        self.assertTrue(initial[1])
        self.assertTrue(initial[2])
        self.assertEqual(initial[3:], ("pending", None))
        ticket_id = self.demo.execute(self.root)
        self.assertEqual(self.checkpoint(), initial[:3] + ("completed", ticket_id))
        self.assertEqual(self.tickets(), [(ticket_id, initial[1], initial[2])])
        for _ in range(3):
            self.assertEqual(load_script().execute(self.root, reuse_key=False), ticket_id)
        self.assertEqual(self.tickets(), [(ticket_id, initial[1], initial[2])])

    def test_response_loss_preserves_pending_after_service_commit(self):
        initial = self.checkpoint()
        with self.assertRaises(TimeoutError):
            self.demo.execute(self.root, lose_response=True)
        self.assertEqual(self.checkpoint(), initial)
        self.assertEqual(self.tickets(), [(1, initial[1], initial[2])])

    def test_reloaded_script_resumes_with_durable_key_without_duplicate(self):
        initial = self.checkpoint()
        with self.assertRaises(TimeoutError):
            self.demo.execute(self.root, lose_response=True)
        reloaded = load_script()
        self.assertIsNot(reloaded, self.demo)
        del self.demo
        ticket_id = reloaded.execute(self.root)
        self.assertEqual(ticket_id, 1)
        self.assertEqual(self.checkpoint(), initial[:3] + ("completed", ticket_id))
        self.assertEqual(self.tickets(), [(ticket_id, initial[1], initial[2])])
        self.assertEqual(load_script().execute(self.root), ticket_id)
        self.assertEqual(len(self.tickets()), 1)

    def test_new_key_on_retry_creates_two_tickets(self):
        initial = self.checkpoint()
        with self.assertRaises(TimeoutError):
            self.demo.execute(self.root, reuse_key=False, lose_response=True)
        self.assertEqual(self.checkpoint(), initial)
        first = self.tickets()
        self.assertEqual(len(first), 1)
        ticket_id = load_script().execute(self.root, reuse_key=False)
        tickets = self.tickets()
        self.assertEqual([row[0] for row in tickets], [1, 2])
        self.assertEqual(tickets[0], first[0])
        self.assertNotEqual(tickets[0][1], tickets[1][1])
        self.assertTrue(all(row[1] != initial[1] for row in tickets))
        self.assertEqual([row[2] for row in tickets], [initial[2], initial[2]])
        self.assertEqual(self.checkpoint(), initial[:3] + ("completed", ticket_id))
        self.assertEqual(ticket_id, 2)
        self.assertEqual(load_script().execute(self.root, reuse_key=False), ticket_id)
        self.assertEqual(self.tickets(), tickets)


if __name__ == "__main__":
    unittest.main()
