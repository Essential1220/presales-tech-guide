"""Offline JSONL, chat-template, deduplication and grouped-split teaching example."""
import json
import re


SFT_SAMPLE = {
    "messages": [
        {"role": "system", "content": "你是虚构公司的制度问答助手。制度：一线城市每晚不超过500元，其他城市不超过350元。"},
        {"role": "user", "content": "一线城市住宿上限是多少？"},
        {"role": "assistant", "content": "每晚不超过500元。"},
    ]
}
DPO_SAMPLE = {
    "prompt": "把“每晚不超过500元”改得简洁一些。",
    "chosen": "每晚最多500元。",
    "rejected": "在相关住宿费用场景下，我们认为500元这一数值比较合适。",
}


def jsonl_line(sample):
    return json.dumps(sample, ensure_ascii=False, separators=(",", ":"))


def render_chat(messages):
    """A deliberately tiny template, not a substitute for the base model's tokenizer."""
    return "".join(f"<{message['role']}>\n{message['content']}\n</{message['role']}>\n"
                   for message in messages)


def normalize_prompt(text):
    return re.sub(r"\s+", "", text).casefold()


def deduplicate(records):
    seen = {}
    unique = []
    duplicates = 0
    for record in records:
        # Context is part of the example identity; normalization needs task-specific review.
        key = (normalize_prompt(record["prompt"]), record.get("context", ""),
               record.get("context_version"))
        if key in seen:
            previous = seen[key]
            if previous["group"] != record["group"]:
                raise ValueError("duplicate crosses source groups; reconcile lineage before splitting")
            if (previous.get("answer") != record.get("answer")
                    or previous.get("label") != record.get("label")):
                raise ValueError("duplicate prompt/context has conflicting supervision")
            duplicates += 1
            continue
        seen[key] = record
        unique.append(record)
    return unique, duplicates


def synthetic_audit_counts(candidates=100, rule_rejected=20, human_rejected=12):
    """All rule survivors are reviewed; these counts do NOT implement a quality judge."""
    if any(type(value) is not int or value < 0
           for value in (candidates, rule_rejected, human_rejected)):
        raise ValueError("counts must be nonnegative integers")
    survivors = candidates - rule_rejected
    if candidates == 0 or survivors <= 0 or not 0 <= human_rejected <= survivors:
        raise ValueError("need candidates and rule survivors, with valid rejection counts")
    retained = survivors - human_rejected
    return {"reviewed": survivors, "retained": retained,
            "human_error_rate": human_rejected / survivors,
            "retention_rate": retained / candidates}


def grouped_split(records):
    """Assign whole source groups; never split variants of one case across sets."""
    groups = sorted({record["group"] for record in records})
    assignment = {"A": "train", "B": "train", "C": "validation", "D": "test"}
    if set(groups) != set(assignment):
        raise ValueError("this teaching example expects groups A through D")
    splits = {"train": [], "validation": [], "test": []}
    for record in records:
        splits[assignment[record["group"]]].append(record)
    group_sets = {name: {row["group"] for row in rows} for name, rows in splits.items()}
    for left in group_sets:
        for right in group_sets:
            if left < right:
                if group_sets[left] & group_sets[right]:
                    raise AssertionError("a source group leaked across splits")
    return splits


def records_example():
    rows = [
        {"group": "A", "prompt": "一线住宿上限？"},
        {"group": "A", "prompt": " 一线住宿上限？ "},
        {"group": "A", "prompt": "一线城市住宿上限是多少？"},
        {"group": "B", "prompt": "其他城市住宿上限？"},
        {"group": "B", "prompt": "非一线住宿上限是多少？"},
        {"group": "B", "prompt": "其他城市的住宿限额？"},
        {"group": "C", "prompt": "住两晚怎么算？"},
        {"group": "C", "prompt": "住宿两晚的总上限？"},
        {"group": "D", "prompt": "超过限额怎么办？"},
        {"group": "D", "prompt": "住宿费用超出上限如何处理？"},
        {"group": "D", "prompt": "超限额的住宿费还能报销吗？"},
        {"group": "D", "prompt": "超过限额怎么办？"},
    ]
    return rows


def main():
    for name, sample in (("SFT", SFT_SAMPLE), ("DPO", DPO_SAMPLE)):
        line = jsonl_line(sample)
        if "\n" in line or json.loads(line) != sample:
            raise AssertionError("JSONL must contain one complete object per physical line")
        print(f"{name} JSONL: {line}")
    print("Rendered SFT chat template:")
    print(render_chat(SFT_SAMPLE["messages"]))
    raw = records_example()
    unique, duplicates = deduplicate(raw)
    splits = grouped_split(unique)
    print(f"raw rows={len(raw)}; exact normalized duplicates removed={duplicates}; unique={len(unique)}")
    for name, rows in splits.items():
        print(f"{name}: rows={len(rows)}; groups={sorted({row['group'] for row in rows})}")
    print("Group-disjoint split verified; near duplicates still require review within their source group.")
    audit = synthetic_audit_counts()
    print(f"Synthetic audit (constructed): reviewed={audit['reviewed']}; retained={audit['retained']}; "
          f"human error among survivors={audit['human_error_rate']:.2%}; "
          f"overall retention={audit['retention_rate']:.2%}")
    print("Records and policies are fictional; no model calls, downloads, or file writes.")


if __name__ == "__main__":
    main()
