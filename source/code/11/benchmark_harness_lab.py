"""Deterministic benchmark arithmetic and checkpoint replay; no network or models."""
import copy
import heapq
import json
import math
from collections import Counter


def finite(value, minimum=0):
    if type(value) not in (int, float) or value < minimum:
        raise ValueError("expected a finite number in range")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("expected a finite number in range")
    return value


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("expected an integer in range")
    return value


def nearest_rank(values, quantile):
    finite(quantile)
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0,1]")
    ordered = sorted(finite(value) for value in values)
    return ordered[math.ceil(quantile * len(ordered)) - 1] if ordered else None


def queue_trace(arrivals, service_ms=100, workers=1):
    integer(workers, 1)
    finite(service_ms)
    if service_ms == 0:
        raise ValueError("service time must be positive")
    arrivals = [finite(value) for value in arrivals]
    if arrivals != sorted(arrivals):
        raise ValueError("arrival times must be ordered")
    free = [0] * workers
    rows = []
    for arrival in arrivals:
        start = max(arrival, heapq.heappop(free))
        end = start + service_ms
        heapq.heappush(free, end)
        rows.append({"arrival_ms": arrival, "start_ms": start, "end_ms": end,
                     "latency_ms": end - arrival})
    return rows


def stream_metrics(planned_ms, sent_ms, token_times_ms, end_ms):
    for value in (planned_ms, sent_ms, end_ms, *token_times_ms):
        finite(value)
    if (not token_times_ms or planned_ms > sent_ms or sent_ms > token_times_ms[0]
            or token_times_ms[-1] > end_ms or list(token_times_ms) != sorted(token_times_ms)):
        raise ValueError("inconsistent timestamps")
    intervals = [right - left for left, right in zip(token_times_ms, token_times_ms[1:])]
    return {"client_queue_ms": sent_ms - planned_ms,
            "ttft_ms": token_times_ms[0] - sent_ms,
            "scheduled_ttft_ms": token_times_ms[0] - planned_ms,
            "tpot_ms": sum(intervals) / len(intervals) if intervals else None,
            "itl_ms": intervals, "e2e_ms": end_ms - sent_ms}


def summarize_attempts(rows, window_ms, ttft_slo_ms, tpot_slo_ms):
    for value in (window_ms, ttft_slo_ms, tpot_slo_ms):
        finite(value)
    if window_ms == 0:
        raise ValueError("window must be positive")
    statuses = {"success", "timeout", "http_error", "protocol_error", "cancelled"}
    ids, counts, successful = set(), Counter(), []
    for row in rows:
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier or identifier in ids or row["status"] not in statuses:
            raise ValueError("duplicate id or invalid terminal status")
        ids.add(identifier)
        counts[row["status"]] += 1
        integer(row["output_tokens"])
        finite(row["end_ms"])
        if row["end_ms"] > window_ms:
            raise ValueError("terminal time exceeds the declared observation window")
        if row["status"] == "success":
            finite(row["ttft_ms"])
            tpot = row["tpot_ms"]
            if row["output_tokens"] < 1 or (row["output_tokens"] == 1) != (tpot is None):
                raise ValueError("invalid TPOT denominator")
            if tpot is not None:
                finite(tpot)
            successful.append(row)
    qualified = [row for row in successful if row["ttft_ms"] <= ttft_slo_ms
                 and (row["tpot_ms"] is None or row["tpot_ms"] <= tpot_slo_ms)]
    seconds = window_ms / 1000
    return {"attempts": len(rows), "successes": len(successful), "statuses": dict(counts),
            "unsuccessful_rate": (len(rows) - len(successful)) / len(rows) if rows else None,
            "goodput_rps": len(qualified) / seconds,
            "successful_output_tokens_per_second": sum(row["output_tokens"] for row in successful) / seconds,
            "ttft_p95_ms": nearest_rank([row["ttft_ms"] for row in successful], .95)}


def example_attempts():
    return [
        {"id": "A", "status": "success", "output_tokens": 3, "ttft_ms": 100, "tpot_ms": 20, "end_ms": 150},
        {"id": "B", "status": "success", "output_tokens": 3, "ttft_ms": 200, "tpot_ms": 100, "end_ms": 410},
        {"id": "C", "status": "success", "output_tokens": 1, "ttft_ms": 100, "tpot_ms": None, "end_ms": 110},
        {"id": "D", "status": "timeout", "output_tokens": 2, "end_ms": 500},
        {"id": "E", "status": "http_error", "output_tokens": 0, "end_ms": 10},
        {"id": "F", "status": "cancelled", "output_tokens": 1, "end_ms": 300},
    ]


def sample_counts(n, successes, k):
    integer(n, 1)
    integer(successes)
    integer(k, 1)
    if successes > n or k > n:
        raise ValueError("require 0<=successes<=n and 1<=k<=n")


def pass_at_k(n, successes, k):
    sample_counts(n, successes, k)
    return 1 - math.comb(n - successes, k) / math.comb(n, k) if n - successes >= k else 1.0


def all_k(n, successes, k):
    sample_counts(n, successes, k)
    return math.comb(successes, k) / math.comb(n, k) if successes >= k else 0.0


def new_snapshot(manifest):
    if (not isinstance(manifest, dict) or set(manifest) != {"task", "graph", "prompt", "tools"}
            or any(not isinstance(value, str) or not value.strip() for value in manifest.values())):
        raise ValueError("explicit task/graph/prompt/tool versions required")
    return {"schema": 1, "manifest": copy.deepcopy(manifest), "attempts": 0,
            "spent_units": 0, "policy": None, "journal": []}


def restore(encoded, expected_manifest):
    state = json.loads(encoded)
    new_snapshot(expected_manifest)
    if (not isinstance(state, dict) or set(state) != set(new_snapshot(expected_manifest))
            or type(state["schema"]) is not int or state["schema"] != 1
            or state["manifest"] != expected_manifest or not isinstance(state["journal"], list)):
        raise ValueError("incompatible checkpoint: migrate explicitly or stop")
    integer(state["attempts"])
    integer(state["spent_units"])
    ids, total = set(), 0
    for index, event in enumerate(state["journal"]):
        if not isinstance(event, dict) or set(event) != {"call_id", "units", "completed", "observation"}:
            raise ValueError("invalid journal event")
        call_id = event["call_id"]
        if not isinstance(call_id, str) or not call_id.strip() or call_id in ids:
            raise ValueError("duplicate journal call id")
        if type(event["completed"]) is not bool or (not event["completed"] and index != len(state["journal"]) - 1):
            raise ValueError("pending operation must be reconciled first")
        ids.add(call_id)
        total += integer(event["units"])
    if state["attempts"] != len(ids) or state["spent_units"] != total:
        raise ValueError("budget does not match journal")
    policy = state["policy"]
    if state["attempts"] == 0:
        if policy is not None:
            raise ValueError("empty checkpoint must have no policy")
    else:
        if not isinstance(policy, dict) or set(policy) != {"max_attempts", "max_units", "deadline"}:
            raise ValueError("missing budget policy")
        integer(policy["max_attempts"], 1)
        integer(policy["max_units"])
        finite(policy["deadline"])
        if state["attempts"] > policy["max_attempts"] or total > policy["max_units"]:
            raise ValueError("checkpoint exceeds policy")
    return state


def reserve_attempt(state, call_id, units, max_attempts, max_units, now, deadline):
    state = restore(json.dumps(state, allow_nan=False), state["manifest"])
    integer(units)
    integer(max_attempts, 1)
    integer(max_units)
    finite(now)
    finite(deadline)
    policy = {"max_attempts": max_attempts, "max_units": max_units, "deadline": deadline}
    if state["policy"] is not None and policy != state["policy"]:
        raise ValueError("resume cannot replace the original budget policy")
    if (not isinstance(call_id, str) or not call_id.strip()
            or any(event["call_id"] == call_id for event in state["journal"])
            or any(not event["completed"] for event in state["journal"])):
        raise ValueError("invalid call or unresolved prior operation")
    if now >= deadline or state["attempts"] >= max_attempts or state["spent_units"] + units > max_units:
        raise ValueError("budget exhausted")
    state["policy"] = policy
    state["attempts"] += 1
    state["spent_units"] += units
    state["journal"].append({"call_id": call_id, "units": units, "completed": False, "observation": None})
    return state


def record_observation(state, call_id, observation):
    state = restore(json.dumps(state, allow_nan=False), state["manifest"])
    if not state["journal"] or state["journal"][-1]["call_id"] != call_id or state["journal"][-1]["completed"]:
        raise ValueError("observation must match the pending call")
    state["journal"][-1].update(completed=True, observation=copy.deepcopy(observation))
    json.dumps(state, allow_nan=False)
    return state


def replay_observations(state):
    state = restore(json.dumps(state, allow_nan=False), state["manifest"])
    return [copy.deepcopy(event["observation"]) for event in state["journal"] if event["completed"]]


def main():
    manifest = {"task": "travel-v1", "graph": "g1", "prompt": "p1", "tools": "t1"}
    state = new_snapshot(manifest)
    state = reserve_attempt(state, "policy-read", 30, 3, 100, 1, 10)
    state = record_observation(state, "policy-read", {"hotel_limit": 600, "version": "policy-v1"})
    restored = restore(json.dumps(state), manifest)
    print(json.dumps({"scope": "离线教学；不发送请求、不加载模型、不执行重放副作用",
        "open_queue": queue_trace([0, 50, 100, 150]),
        "attempt_report": summarize_attempts(example_attempts(), 1000, 150, 50),
        "pass_at_2": pass_at_k(5, 2, 2), "all_2": all_k(5, 2, 2),
        "restored_attempts": restored["attempts"], "restored_spent_units": restored["spent_units"],
        "replayed_observations": replay_observations(restored)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
