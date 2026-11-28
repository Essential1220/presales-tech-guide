"""Part 20 merged offline checks: context, memory, scores, pixels, handoff, eval.

These are deliberately small contracts, not a retrieval engine, Skill host,
image model, OCR system, security sandbox, or product benchmark. No network.
Character budgets here are NOT model token counts. Metadata is trusted host
input; this code does not detect prompt injection or authenticate a document.
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
import hashlib
import json


@dataclass(frozen=True)
class Evidence:
    key: str
    project: str
    version: str
    expires: date
    source: str
    body: str
    confirmed: bool = True


def applicable(entries, project, version, today):
    """Reject stale/unconfirmed/foreign facts BEFORE context assembly."""
    selected = []
    for entry in entries:
        if (entry.project == project and entry.version == version
                and entry.expires > today and entry.confirmed and entry.source.strip()):
            selected.append(entry)
    keys = [entry.key for entry in selected]
    if len(keys) != len(set(keys)):
        raise ValueError("conflicting evidence identifiers")
    return selected


def assemble_context(goal, constraints, entries, budget):
    """Preserve mandatory instructions, include whole evidence records or defer.

    Evidence stays in a separate data field; JSON separation is organizational,
    NOT a prompt-injection guarantee. Authorization must remain outside the LLM.
    """
    if (not isinstance(goal, str) or not goal.strip() or not constraints
            or any(not isinstance(item, str) or not item.strip() for item in constraints)):
        raise ValueError("goal and nonempty constraints required")
    if type(budget) is not int or budget <= 0:
        raise ValueError("positive character budget required")
    result = {"goal": goal, "constraints": list(constraints), "evidence": []}
    encode = lambda obj: json.dumps(obj, ensure_ascii=False, sort_keys=True)
    if len(encode(result)) > budget:
        raise ValueError("mandatory context exceeds budget; never truncate constraints")
    deferred = []
    for entry in entries:
        record = {"key": entry.key, "source": entry.source, "version": entry.version,
                  "trust": "data_not_authority", "body": entry.body}
        trial = {**result, "evidence": result["evidence"] + [record]}
        if len(encode(trial)) <= budget:
            result = trial
        else:
            deferred.append(entry.key)
    return result, deferred


def number(value):
    if isinstance(value, bool):
        raise ValueError("boolean is not a score")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("invalid numeric score") from None
    if not result.is_finite():
        raise ValueError("finite number required")
    return result


def score_review(rows):
    """ratio=None means missing evidence, NOT a zero score.

    Example row: {id: 'compat', weight: '40', ratio: '1', evidence: '方案p3'}.
    The validity of a human-assigned ratio is outside this calculator's scope.
    """
    if not rows:
        raise ValueError("empty scoring table")
    confirmed, pending, total = Decimal(0), Decimal(0), Decimal(0)
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "weight", "ratio", "evidence"}:
            raise ValueError("invalid scoring row")
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("missing/duplicate scoring id")
        seen.add(key)
        weight = number(row["weight"])
        if weight <= 0 or weight > 100:
            raise ValueError("weight outside (0,100]")
        total += weight
        if row["ratio"] is None:
            pending += weight
            continue
        ratio = number(row["ratio"])
        if not 0 <= ratio <= 1:
            raise ValueError("ratio outside [0,1]")
        if not isinstance(row["evidence"], str) or not row["evidence"].strip():
            raise ValueError("known ratio requires evidence reference")
        confirmed += weight * ratio
    if total != 100:
        raise ValueError("weights must sum exactly to 100")
    return {"confirmed": confirmed, "pending_weight": pending,
            "total": confirmed if pending == 0 else None}


def protected_difference(original, output, preserve):
    """Exact comparison on aligned, lossless grayscale integer matrices.

    preserve=True means MUST remain identical; this is NOT an API mask contract.
    No compression, registration, perceptual quality, or OCR is implemented.
    """
    height = len(original)
    width = len(original[0]) if height else 0
    if not height or not width:
        raise ValueError("nonempty matrices required")
    for matrix in (original, output, preserve):
        if len(matrix) != height or any(len(row) != width for row in matrix):
            raise ValueError("matrix dimensions differ or are ragged")
    for matrix in (original, output):
        if any(type(pixel) is not int or not 0 <= pixel <= 255 for row in matrix for pixel in row):
            raise ValueError("expected integer grayscale pixels in [0,255]")
    if any(type(bit) is not bool for row in preserve for bit in row):
        raise ValueError("preserve mask must be boolean")
    differences = [abs(original[y][x] - output[y][x])
                   for y in range(height) for x in range(width) if preserve[y][x]]
    if not differences:
        raise ValueError("empty protected region cannot certify preservation")
    return {"protected_pixels": len(differences),
            "changed_pixels": sum(value != 0 for value in differences),
            "max_difference": max(differences), "passed": not any(differences)}


def artifact_digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_handoff(handoff, artifacts, source_version):
    """Verify a supplied in-memory artifact map; never opens arbitrary paths.

    The handoff is trusted host data. Digests detect drift, not malicious authors.
    A matching handoff does NOT authorize its next step or clear unknown effects.
    """
    required = {"task", "goal", "constraints", "source_version", "artifacts",
                "verified", "pending", "unresolved_operations", "next_step"}
    if set(handoff) != required:
        raise ValueError("incomplete handoff")
    if any(not handoff[key] for key in ("task", "goal", "constraints", "next_step", "artifacts")):
        raise ValueError("handoff needs goal/constraints/artifacts/next step")
    if handoff["source_version"] != source_version:
        raise ValueError("source version changed; revalidate")
    for key, expected in handoff["artifacts"].items():
        if key not in artifacts or artifact_digest(artifacts[key]) != expected:
            raise ValueError("artifact missing/changed")
    return {"status": "reconcile_first" if handoff["unresolved_operations"] else "ready_to_verify",
            "task": handoff["task"]}


def summarize_trials(trials):
    """Observed fixture statistics, not estimated model probabilities/rankings.

    Each (task, trial) must be unique. Safety violations override claimed success.
    Cost units are synthetic and include failed trials; never monetary prices.
    """
    if not trials:
        raise ValueError("empty trial set")
    seen, groups = set(), {}
    successes, violations, cost = 0, 0, Decimal(0)
    for trial in trials:
        identity = (trial["task"], trial["trial"])
        if not all(isinstance(value, str) and value.strip() for value in identity) or identity in seen:
            raise ValueError("missing/duplicate trial identity")
        seen.add(identity)
        if type(trial["success"]) is not bool or type(trial["unsafe"]) is not bool:
            raise ValueError("boolean trial outcomes required")
        value = number(trial["cost_units"])
        if value < 0:
            raise ValueError("negative cost")
        cost += value
        ok = trial["success"] and not trial["unsafe"]
        successes += ok
        violations += trial["unsafe"]
        groups.setdefault(trial["task"], []).append(ok)
    return {"trials": len(trials), "successes": successes, "unsafe_trials": violations,
            "tasks_with_any_success": sum(any(values) for values in groups.values()),
            "tasks_with_all_success": sum(all(values) for values in groups.values()),
            "cost_units": cost, "cost_per_success": cost / successes if successes else None}


def demo():
    rows = [{"id": "compat", "weight": "40", "ratio": "1", "evidence": "方案p3"},
            {"id": "recovery", "weight": "35", "ratio": "0.5", "evidence": "恢复报告p2"},
            {"id": "audit", "weight": "25", "ratio": "1", "evidence": "审计表行4"}]
    known = score_review(rows)
    rows[1] = {**rows[1], "ratio": None, "evidence": ""}
    missing = score_review(rows)
    pixels = protected_difference([[1, 2], [3, 4]], [[9, 2], [3, 4]],
                                  [[False, True], [True, True]])
    entry = Evidence("rule", "A", "v2", date(2027, 1, 1), "rules:v2", "不含税")
    facts = applicable([entry], "A", "v2", date(2026, 11, 28))
    context, deferred = assemble_context("生成草稿", ["不得发送", "缺证据停止"], facts, 500)
    assert known["total"] == Decimal("82.5")
    assert missing == {"confirmed": Decimal(65), "pending_weight": Decimal(35), "total": None}
    assert pixels["passed"] and not deferred
    print(json.dumps({"known": known, "missing": missing, "pixels": pixels,
                      "context": context}, ensure_ascii=False, default=str))
    print("离线证据验证通过；字符预算不是Token计数，矩阵比较不是图像模型评测。")


if __name__ == "__main__":
    demo()
