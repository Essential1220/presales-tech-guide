"""Offline packing/resume, sharding arithmetic and artifact contracts; no model loading."""
import hashlib
import json
import math


def positive_int(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError("integer out of range")
    return value


def finite(value, minimum=None):
    if type(value) not in (int, float):
        raise ValueError("finite numeric value required")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (minimum is not None and value < minimum):
        raise ValueError("finite numeric value out of range")
    return value


class PackedReader:
    def __init__(self, documents, eos, block_size, tokenizer_revision,
                 rank=0, world_size=1, isolate_documents=False):
        positive_int(eos, 0)
        positive_int(block_size)
        positive_int(world_size)
        positive_int(rank, 0)
        if rank >= world_size or type(isolate_documents) is not bool:
            raise ValueError("invalid rank or isolation flag")
        if not isinstance(tokenizer_revision, str) or not tokenizer_revision.strip():
            raise ValueError("fixed tokenizer revision required")
        if not isinstance(documents, list) or not documents:
            raise ValueError("nonempty ordered document list required")
        self.stream, self.segments, self.positions = [], [], []
        for doc_id, tokens in enumerate(documents):
            if not isinstance(tokens, list):
                raise ValueError("document must contain token ids")
            for token in tokens:
                positive_int(token, 0)
            if eos in tokens:
                raise ValueError("EOS must not be embedded in raw document ids")
            row = tokens + [eos]
            self.stream.extend(row)
            self.segments.extend([doc_id] * len(row))
            self.positions.extend(range(len(row)))
        self.block_size, self.rank, self.world_size = block_size, rank, world_size
        self.isolate = isolate_documents
        self.cursor = 0
        self.total_blocks = (len(self.stream) - 1) // block_size
        self.local_blocks = len(range(rank, self.total_blocks, world_size))
        encoded = json.dumps(documents, separators=(",", ":")).encode()
        self.identity = {"schema": 1, "corpus_sha256": hashlib.sha256(encoded).hexdigest(),
                         "eos": eos, "block_size": block_size,
                         "tokenizer_revision": tokenizer_revision, "rank": rank,
                         "world_size": world_size, "isolate_documents": isolate_documents}

    def next_batch(self):
        block = self.rank + self.cursor * self.world_size
        if block >= self.total_blocks:
            raise StopIteration
        start, end = block * self.block_size, (block + 1) * self.block_size
        segments = self.segments[start:end]
        mask = [True] * self.block_size
        positions = list(range(self.block_size))
        if self.isolate:
            mask = [self.segments[i] == self.segments[i + 1] for i in range(start, end)]
            positions = self.positions[start:end]
        attention = [[j <= i and (not self.isolate or segments[i] == segments[j])
                      for j in range(self.block_size)] for i in range(self.block_size)]
        self.cursor += 1
        return {"global_block": block, "input_ids": self.stream[start:end],
                "labels": self.stream[start + 1:end + 1], "loss_mask": mask,
                "position_ids": positions, "attention_mask": attention}

    def state_dict(self):
        return {**self.identity, "cursor": self.cursor}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or set(state) != set(self.identity) | {"cursor"}:
            raise ValueError("checkpoint shape mismatch")
        if any(type(state[k]) is not type(v) or state[k] != v for k, v in self.identity.items()):
            raise ValueError("corpus, tokenizer, packing or worker layout changed")
        positive_int(state["cursor"], 0)
        if state["cursor"] > self.local_blocks:
            raise ValueError("cursor exceeds local block count")
        self.cursor = state["cursor"]


def gradient_inputs(local_gradient_sums, valid_counts):
    if not local_gradient_sums or len(local_gradient_sums) != len(valid_counts):
        raise ValueError("gradient sums and counts must be nonempty and aligned")
    for value in local_gradient_sums:
        finite(value)
    for count in valid_counts:
        positive_int(count, 0)
    total = sum(valid_counts)
    if not total:
        raise ValueError("global batch has no valid targets")
    return total


def global_mean_gradient(local_gradient_sums, valid_counts):
    total = gradient_inputs(local_gradient_sums, valid_counts)
    return sum(local_gradient_sums) / total


def ddp_scaled_gradients(local_gradient_sums, valid_counts):
    total = gradient_inputs(local_gradient_sums, valid_counts)
    world = len(valid_counts)
    return [world * gradient / total for gradient in local_gradient_sums]


def zero_state_bytes(parameters, world_size):
    positive_int(parameters)
    positive_int(world_size)
    weights, gradients, optimizer = 2 * parameters, 2 * parameters, 12 * parameters
    return {"replicated": weights + gradients + optimizer,
            "zero1": weights + gradients + optimizer / world_size,
            "zero2": weights + (gradients + optimizer) / world_size,
            "zero3": (weights + gradients + optimizer) / world_size}


def ring_allreduce_send_bytes(gradient_bytes, world_size):
    positive_int(gradient_bytes, 0)
    positive_int(world_size)
    return 2 * (world_size - 1) / world_size * gradient_bytes


def pipeline_utilization(microbatches, stages):
    positive_int(microbatches)
    positive_int(stages)
    return microbatches / (microbatches + stages - 1)


def speculative_one_step(target, draft):
    if not target or len(target) != len(draft):
        raise ValueError("matching probability vectors required")
    for probabilities in (target, draft):
        for value in probabilities:
            finite(value, 0)
        if not math.isclose(sum(probabilities), 1, rel_tol=0, abs_tol=1e-12):
            raise ValueError("probabilities must sum to one")
    accepted = [min(p, q) for p, q in zip(target, draft)]
    rejected = [max(p - q, 0) for p, q in zip(target, draft)]
    mass = sum(rejected)
    residual = [value / mass for value in rejected] if mass else None
    return {"acceptance_probability": sum(accepted), "residual": residual,
            "final": [a + r for a, r in zip(accepted, rejected)]}


def covered_time(intervals):
    rows = []
    for start, end in intervals:
        finite(start, 0)
        finite(end, 0)
        if end < start:
            raise ValueError("interval ends before it starts")
        rows.append((start, end))
    total, last = 0, 0
    for start, end in sorted(rows):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return total


def valid_token_throughput(valid_tokens, step_ms):
    positive_int(valid_tokens, 0)
    finite(step_ms, 0)
    if not step_ms:
        raise ValueError("positive step duration required")
    return valid_tokens * 1000 / step_ms


def verify_stage_transfer(source, target):
    if not isinstance(source, dict) or not isinstance(target, dict):
        raise ValueError("stage manifests must be objects")
    for key in ("base_revision", "tokenizer_revision", "template_digest"):
        if not isinstance(source.get(key), str) or not source[key].strip() or source[key] != target.get(key):
            raise ValueError(f"incompatible {key}")
    if (not isinstance(source.get("artifact_digest"), str) or not source["artifact_digest"].strip()
            or source["artifact_digest"] != target.get("parent_artifact_digest")):
        raise ValueError("GRPO parent weights do not match the SFT artifact")
    return "compatible_manifest"


def verify_logits(expected, actual, atol=1e-6):
    finite(atol, 0)
    if not expected or len(expected) != len(actual):
        raise ValueError("logit batch shape mismatch")
    for left, right in zip(expected, actual):
        if not left or len(left) != len(right):
            raise ValueError("logit row shape mismatch")
        for a, b in zip(left, right):
            finite(a)
            finite(b)
            if abs(a - b) > atol:
                raise ValueError("reloaded logits exceed tolerance")
    return "within_tolerance"


def main():
    reader = PackedReader([[10, 11, 12], [20, 21], [30]], 99, 4, "tokenizer-v1", isolate_documents=True)
    first = reader.next_batch()
    snapshot = json.loads(json.dumps(reader.state_dict()))
    expected = reader.next_batch()
    restored = PackedReader([[10, 11, 12], [20, 21], [30]], 99, 4, "tokenizer-v1", isolate_documents=True)
    restored.load_state_dict(snapshot)
    assert restored.next_batch() == expected
    print(json.dumps({"scope": "离线教学；不执行多卡通信或真实模型训练",
        "first_packed_block": first, "resume_matches_uninterrupted": True,
        "model_state_bytes_7b_four_ranks": zero_state_bytes(7_000_000_000, 4),
        "weighted_global_gradient": global_mean_gradient([10, 18], [2, 1]),
        "unweighted_rank_mean": (10 / 2 + 18) / 2,
        "ring_sent_bytes_per_rank": ring_allreduce_send_bytes(14_000_000_000, 4),
        "pipeline_ideal_utilization": pipeline_utilization(8, 4),
        "speculative_one_step": speculative_one_step([.6, .4], [.8, .2]),
        "valid_tokens_per_second": valid_token_throughput(2048, 160)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
