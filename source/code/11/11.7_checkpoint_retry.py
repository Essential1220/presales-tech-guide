"""纯本地确定性恢复模拟：不是 LLM 自主 Agent，也不是真沙箱。"""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def prepare(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    with closing(sqlite3.connect(root / "checkpoint.sqlite")) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, "
            "operation_key TEXT NOT NULL, title TEXT NOT NULL, "
            "status TEXT NOT NULL CHECK(status IN ('pending', 'completed')), "
            "ticket_id INTEGER)"
        )
        db.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, 'pending', NULL) "
            "ON CONFLICT(job_id) DO NOTHING",
            ("job-11.7", "create-ticket:job-11.7", "Checkpoint retry demo"),
        )
    with closing(sqlite3.connect(root / "service.sqlite")) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "request_key TEXT NOT NULL UNIQUE, title TEXT NOT NULL)"
        )


def _ticket_service(root, request_key, title):
    with closing(sqlite3.connect(root / "service.sqlite")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT id, title FROM tickets WHERE request_key = ?", (request_key,)
        ).fetchone()
        if existing:
            if existing[1] != title:
                raise ValueError("同一操作键不能绑定不同参数")
            ticket_id = existing[0]
        else:
            ticket_id = db.execute(
                "INSERT INTO tickets (request_key, title) VALUES (?, ?)",
                (request_key, title),
            ).lastrowid
    return ticket_id


def execute(root, reuse_key=True, lose_response=False):
    root = Path(root)
    with closing(sqlite3.connect(root / "checkpoint.sqlite")) as db:
        job_id, operation_key, title, status, ticket_id = db.execute(
            "SELECT job_id, operation_key, title, status, ticket_id "
            "FROM jobs WHERE job_id = ?", ("job-11.7",)
        ).fetchone()
    if status == "completed":
        return ticket_id
    request_key = operation_key if reuse_key else str(uuid4())
    ticket_id = _ticket_service(root, request_key, title)
    if lose_response:
        raise TimeoutError("模拟响应丢失：服务已提交，checkpoint 仍为 pending")
    with closing(sqlite3.connect(root / "checkpoint.sqlite")) as db, db:
        db.execute(
            "UPDATE jobs SET status = 'completed', ticket_id = ? WHERE job_id = ?",
            (ticket_id, job_id),
        )
    return ticket_id


def snapshot(root):
    root = Path(root)
    with closing(sqlite3.connect(root / "checkpoint.sqlite")) as db:
        status, ticket_id = db.execute(
            "SELECT status, ticket_id FROM jobs WHERE job_id = ?", ("job-11.7",)
        ).fetchone()
    with closing(sqlite3.connect(root / "service.sqlite")) as db:
        count = db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    return {"status": status, "ticket_id": ticket_id, "tickets": count}


def main():
    print("纯本地临时 SQLite 确定性模拟；不是 LLM 自主 Agent，也不是真沙箱。")
    print("不联网、不使用 API/密钥、不访问真实业务；非实际网络或强杀进程验证。")
    print("两个库独立提交；故障通过服务提交后的 TimeoutError 显式注入。")
    for reuse_key, label in ((True, "正确模式：复用业务 key"),
                            (False, "反例模式：每次新 UUID key")):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prepare(root)
            try:
                execute(root, reuse_key=reuse_key, lose_response=True)
            except TimeoutError:
                print(f"{label} | 响应丢失后：{snapshot(root)}")
            execute(root, reuse_key=reuse_key)
            result = snapshot(root)
            print(f"{label} | 恢复后：{result}，实际 {result['tickets']} 张工单")


if __name__ == "__main__":
    main()
