"""Part 20 offline lab: approval binding, durable intent, reconciliation, replay.

Standard library only. Two SQLite files stand in for independent systems.
No model, network, subprocess, real credential, or product SDK is used.
Single-worker teaching runner: not a production auth server, sandbox, or lease
implementation. Approval objects are trusted host input, NEVER model arguments.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


@contextmanager
def database(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def validate_request(request):
    if not isinstance(request, dict) or set(request) != {"project", "device", "text"}:
        raise ValueError("request must contain exactly project/device/text")
    for key, value in request.items():
        if not isinstance(value, str) or not value.strip() or len(value) > 1000:
            raise ValueError(f"invalid request field: {key}")


def envelope(principal, request):
    validate_request(request)
    if not isinstance(principal, str) or not principal.strip():
        raise ValueError("principal required")
    return {"principal": principal, "action": "create_ticket", "request": request}


@dataclass(frozen=True)
class Approval:
    operation_key: str
    principal: str
    project: str
    action: str
    request_digest: str
    expires_at: int

    def permits(self, key, principal, request, now):
        return (self.operation_key == key and self.principal == principal
                and self.project == request["project"]
                and self.action == "create_ticket"
                and self.request_digest == digest(envelope(principal, request))
                and self.expires_at > now)


class TicketService:
    """Simulated remote service: atomic idempotency key + business record.

    grants are supplied by trusted host code, not request JSON. lookup returns
    a strongly consistent record here; real APIs must document that contract.
    """
    def __init__(self, path, grants, *, idempotent=True):
        self.path = Path(path)
        self.grants = {actor: set(projects) for actor, projects in grants.items()}
        self.idempotent = idempotent
        with database(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY, operation_key TEXT UNIQUE,
                actor TEXT NOT NULL, fingerprint TEXT NOT NULL, body TEXT NOT NULL)
            """)

    def authorize(self, principal, project):
        if project not in self.grants.get(principal, set()):
            raise PermissionError("project denied by business service")

    def create(self, key, principal, request, *, lose_response=False):
        value = envelope(principal, request)
        self.authorize(principal, request["project"])
        fingerprint = digest(value)
        # IMMEDIATE serializes key check + insert, including concurrent callers.
        with database(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM tickets WHERE operation_key=?", (key,)).fetchone()
            if row is not None:
                if row["actor"] != principal or row["fingerprint"] != fingerprint:
                    raise ValueError("operation key reused with different request")
                ticket_id = row["id"]
            else:
                cursor = db.execute(
                    "INSERT INTO tickets(operation_key,actor,fingerprint,body) VALUES(?,?,?,?)",
                    (key if self.idempotent else None, principal, fingerprint, canonical(value)))
                ticket_id = cursor.lastrowid
        # The transaction is already committed when the response is lost.
        if lose_response:
            raise TimeoutError("committed, response lost (fault injection)")
        return ticket_id

    def lookup(self, key, principal, request):
        self.authorize(principal, request["project"])
        if not self.idempotent:
            return None  # this fixture deliberately has no reliable query key
        with database(self.path) as db:
            row = db.execute("SELECT * FROM tickets WHERE operation_key=?", (key,)).fetchone()
        if row is None:
            return None
        if row["actor"] != principal or row["fingerprint"] != digest(envelope(principal, request)):
            raise ValueError("remote record does not match intended operation")
        return row["id"]

    def count(self):
        """Test inspection only; not an exposed Agent tool."""
        with database(self.path) as db:
            return db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]


class Runner:
    def __init__(self, path, service, grants):
        self.path = Path(path)
        self.service = service
        self.grants = {actor: set(projects) for actor, projects in grants.items()}
        with database(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                operation_key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                body TEXT NOT NULL, state TEXT NOT NULL, ticket_id INTEGER)
            """)
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, operation_key TEXT NOT NULL,
                state TEXT NOT NULL, reason TEXT NOT NULL)
            """)

    def prepare(self, key, principal, request):
        if not isinstance(key, str) or not key.strip():
            raise ValueError("stable operation key required")
        value = envelope(principal, request)
        body, fingerprint = canonical(value), digest(value)
        with database(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT fingerprint FROM tasks WHERE operation_key=?", (key,)).fetchone()
            if row:
                if row["fingerprint"] != fingerprint:
                    raise ValueError("local operation key conflict")
                return
            db.execute("INSERT INTO tasks VALUES(?,?,?,?,NULL)",
                       (key, fingerprint, body, "prepared"))
            db.execute("INSERT INTO events(operation_key,state,reason) VALUES(?,?,?)",
                       (key, "prepared", "intent persisted"))

    def task(self, key):
        with database(self.path) as db:
            row = db.execute("SELECT * FROM tasks WHERE operation_key=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return dict(row)

    def transition(self, key, state, reason, ticket_id=None):
        with database(self.path) as db:
            db.execute("UPDATE tasks SET state=?,ticket_id=? WHERE operation_key=?",
                       (state, ticket_id, key))
            db.execute("INSERT INTO events(operation_key,state,reason) VALUES(?,?,?)",
                       (key, state, reason))

    def run(self, key, principal, approval, now, *, lose_response=False):
        task = self.task(key)
        value = json.loads(task["body"])
        if digest(value) != task["fingerprint"]:
            raise ValueError("checkpoint fingerprint mismatch")
        request = value["request"]
        validate_request(request)
        if (principal != value["principal"]
                or request["project"] not in self.grants.get(principal, set())):
            raise PermissionError("current host policy denies actor/project")
        if task["state"] == "succeeded":
            # Re-check business state, not just the local success bit.
            if self.service.lookup(key, principal, request) == task["ticket_id"]:
                return {"status": "succeeded", "ticket_id": task["ticket_id"]}
            raise ValueError("completed checkpoint no longer matches business state")
        if task["state"] in {"in_flight", "unknown"}:
            if not self.service.idempotent:
                return {"status": "manual_reconciliation", "unresolved": task["state"]}
            ticket_id = self.service.lookup(key, principal, request)
            if ticket_id is not None:
                self.transition(key, "succeeded", "remote record reconciled", ticket_id)
                return {"status": "succeeded", "ticket_id": ticket_id}
        if approval is None or not approval.permits(key, principal, request, now):
            return {"status": "waiting_approval", "unresolved": task["state"]}
        self.transition(key, "in_flight", "authorized dispatch")
        try:
            ticket_id = self.service.create(key, principal, request, lose_response=lose_response)
        except TimeoutError:
            self.transition(key, "unknown", "remote outcome must be reconciled")
            return {"status": "unknown"}
        self.transition(key, "succeeded", "business receipt saved", ticket_id)
        return {"status": "succeeded", "ticket_id": ticket_id}

    def trace(self, key):
        with database(self.path) as db:
            return [dict(row) for row in db.execute(
                "SELECT seq,state,reason FROM events WHERE operation_key=? ORDER BY seq", (key,))]


def replay_states(events):
    """Read-only trace validation; NEVER executes the recorded tools.

    Structural validation, not a tamper-proof audit or business-state proof.
    """
    allowed = {None: {"prepared"}, "prepared": {"in_flight"},
               "in_flight": {"unknown", "succeeded"},
               "unknown": {"in_flight", "succeeded"}, "succeeded": set()}
    previous, last_seq = None, 0
    for event in events:
        if event["seq"] <= last_seq or event["state"] not in allowed[previous]:
            raise ValueError("invalid trace order/transition")
        previous, last_seq = event["state"], event["seq"]
    if previous is None:
        raise ValueError("empty trace")
    return previous


def demo():
    request = {"project": "A", "device": "P-17", "text": "检查振动异常，待人工处置"}
    grants = {"alice": {"A"}}
    approval = Approval("A:P-17:repair:1", "alice", "A", "create_ticket",
                        digest(envelope("alice", request)), 100)
    with tempfile.TemporaryDirectory(prefix="part20-runtime-") as directory:
        root = Path(directory)
        service = TicketService(root / "remote.sqlite", grants)
        runner = Runner(root / "tasks.sqlite", service, grants)
        runner.prepare("A:P-17:repair:1", "alice", request)
        before = runner.run("A:P-17:repair:1", "alice", approval, 1, lose_response=True)
        restarted = Runner(root / "tasks.sqlite", TicketService(root / "remote.sqlite", grants), grants)
        after = restarted.run("A:P-17:repair:1", "alice", approval, 2)
        trace = restarted.trace("A:P-17:repair:1")
        assert before["status"] == "unknown"
        assert after["status"] == "succeeded" and service.count() == 1
        assert replay_states(trace) == "succeeded"
        print(canonical({"before_restart": before, "after_restart": after,
                         "remote_tickets": service.count(), "trace": trace}))
    print("离线恢复验证通过；未调用模型/API，未验证生产隔离或产品兼容性。")


if __name__ == "__main__":
    demo()
