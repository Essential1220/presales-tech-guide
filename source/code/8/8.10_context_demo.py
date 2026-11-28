"""上下文预算、RAG 检索与长期记忆的确定性教学演示。

token_count 是人为声明的 token 单位，不调用分词器；日期用整数天，不取系统时间。
不联网、不调用模型。在仓库根目录执行：python source/code/8/8.10_context_demo.py
"""

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class ContextItem:
    item_id: str
    kind: str
    text: str
    token_count: int
    pinned: bool = False
    source: str = ""


CONTEXT_ITEMS = (
    ContextItem("goal", "目标", "核对差旅制度并给出带来源的回答", 40, True, "用户任务"),
    ContextItem("constraints", "约束", "不得虚构；证据缺失时说明未知", 60, True, "系统约束"),
    ContextItem("tools", "工具说明", "search_policy 的输入输出说明", 150, True, "工具注册表"),
    ContextItem("evidence", "最新证据", "住宿上限 600 元", 120, True, "差旅制度 v3"),
    ContextItem("old-log", "旧日志", "前序检索、失败重试与中间输出", 900, False, "运行日志"),
    ContextItem("stale-summary", "旧摘要", "早期任务的摘要", 200, False, "历史会话"),
)

DOCUMENTS = (
    {"id": "D1", "text": "退款需在 7 天内申请", "tags": ("退款",), "tokens": 300,
     "tenant": "tenant-a", "active": True, "source": "售后制度 v2"},
    {"id": "D2", "text": "发票需合规", "tags": ("发票",), "tokens": 180,
     "tenant": "tenant-a", "active": True, "source": "财务制度 v1"},
    {"id": "D3", "text": "其他租户的退款资料", "tags": ("退款",), "tokens": 500,
     "tenant": "tenant-b", "active": True, "source": "外部资料"},
    {"id": "D4", "text": "旧版退款期限 14 天", "tags": ("退款",), "tokens": 250,
     "tenant": "tenant-a", "active": False, "source": "售后制度 v1"},
)


@dataclass(frozen=True)
class MemoryRecord:
    key: str
    value: str
    source: str
    tenant: str
    tags: tuple
    token_count: int
    observed_day: int
    expires_day: int | None = None


MEMORY = (
    MemoryRecord("preference", "先给结论", "用户明确偏好", "tenant-a", ("偏好",), 30, 1),
    MemoryRecord("policy-current", "住宿上限 600 元", "差旅制度 v3", "tenant-a",
                 ("差旅", "住宿"), 50, 2, 20),
    MemoryRecord("policy-old", "住宿上限 800 元", "差旅制度 v1", "tenant-a",
                 ("差旅", "住宿"), 50, 1, 5),
    MemoryRecord("other-tenant", "其他租户的偏好", "用户明确偏好", "tenant-b", ("偏好",), 30, 1),
)


def pack_context(items, budget):
    """固定项优先；返回归档计划，不实际写存储或修改任何模型会话。"""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("预算必须是非负整数")
    items = list(items)
    if any(not isinstance(item.token_count, int) or isinstance(item.token_count, bool)
           or item.token_count < 0 for item in items):
        raise ValueError("每项 Token 数必须是非负整数")
    if len({item.item_id for item in items}) != len(items):
        raise ValueError("上下文项标识不能重复")
    pinned = [item for item in items if item.pinned]
    optional = [item for item in items if not item.pinned]
    used = sum(item.token_count for item in pinned)
    if used > budget:
        raise ValueError("固定项已超过上下文预算")
    kept = list(pinned)
    archived = []
    for item in optional:
        if used + item.token_count <= budget:
            kept.append(item)
            used += item.token_count
        else:
            archived.append(item.item_id)
    return {
        "保留": [item.item_id for item in kept],
        "归档": archived,
        "使用Token": used,
        "剩余Token": budget - used,
        "保留来源": [item.source for item in kept if item.source],
    }


def retrieve_documents(query_tags, tenant, top_k=1):
    """先过滤租户与有效期，再按标签重合排序。"""
    if top_k < 1:
        raise ValueError("top_k 必须至少为 1")
    allowed = [doc for doc in DOCUMENTS if doc["tenant"] == tenant and doc["active"]]
    scored = [(sum(tag in doc["tags"] for tag in query_tags), doc) for doc in allowed]
    scored = [(score, doc) for score, doc in scored if score > 0]
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [doc for _, doc in scored[:top_k]]


def retrieve_memory(query_tags, tenant, today, top_k=2):
    """按租户、标签及 [observed_day, expires_day) 过滤；不自动裁决冲突。"""
    if top_k < 1:
        raise ValueError("top_k 必须至少为 1")
    allowed = [
        record for record in MEMORY
        if record.tenant == tenant and record.observed_day <= today
        and (record.expires_day is None or today < record.expires_day)
    ]
    scored = [(sum(tag in record.tags for tag in query_tags), record) for record in allowed]
    scored = [(score, record) for score, record in scored if score > 0]
    scored.sort(key=lambda pair: (-pair[0], pair[1].key))
    return [record for _, record in scored[:top_k]]


def main():
    documents = retrieve_documents(("退款",), "tenant-a")
    memory = retrieve_memory(("差旅", "住宿"), "tenant-a", today=10)
    output = {
        "上下文预算": pack_context(CONTEXT_ITEMS, budget=400),
        "RAG检索": {
            "文档": documents,
            "检索Token": sum(doc["tokens"] for doc in documents),
            "过滤说明": "D3 属于其他租户，D4 已失效，均不返回",
        },
        "长期记忆": {
            "记录": [
                {"key": record.key, "value": record.value, "source": record.source,
                 "失效日": record.expires_day}
                for record in memory
            ],
            "记忆Token": sum(record.token_count for record in memory),
            "冲突处理": "policy-old 在第 5 天失效；第 10 天只返回 policy-current",
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
