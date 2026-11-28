# -*- coding: utf-8 -*-
"""Part 6 small source-traceable graph and manually defined communities."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    relation: str
    evidence: str


EDGES = (
    Edge("甲项目", "U17", "负责人", "R1"),
    Edge("乙项目", "U17", "负责人", "R2"),
    Edge("丙项目", "U17", "负责人", "R3"),
    Edge("乙项目", "延期", "当前状态", "R4"),
    Edge("丙项目", "正常", "当前状态", "R5"),
    Edge("乙项目", "采购", "卡点", "R6"),
    Edge("丁项目", "采购", "卡点", "R7"),
)
COMMUNITIES = (
    ("人员协作", frozenset({"甲项目", "乙项目", "丙项目", "U17"})),
    ("交付风险", frozenset({"乙项目", "丙项目", "丁项目", "延期", "正常", "采购"})),
)


def nodes():
    return sorted({node for edge in EDGES for node in (edge.source, edge.target)})


def shortest_path(start, goal):
    queue = deque([(start, [start])])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        if node == goal:
            return path
        for edge in EDGES:
            neighbor = edge.target if edge.source == node else edge.source if edge.target == node else None
            if neighbor is not None and neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None


def projects_of(person):
    return [edge.source for edge in EDGES if edge.target == person and edge.relation == "负责人"]


def community_edge_counts():
    result = {}
    for name, members in COMMUNITIES:
        result[name] = sum(edge.source in members and edge.target in members for edge in EDGES)
    return result


def main():
    print("离线教学：手设实体关系与社区；没有调用生成模型，也不是社区发现算法评测。")
    print("节点:", nodes())
    print("节点数=", len(nodes()), "；关系数=", len(EDGES))
    for edge in EDGES:
        print(f"{edge.source} --{edge.relation}--> {edge.target}；来源={edge.evidence}")
    print("U17负责项目:", projects_of("U17"), "；数量=", len(projects_of("U17")))
    print("甲项目到延期最短路径:", shortest_path("甲项目", "延期"),
          "；边数=", len(shortest_path("甲项目", "延期")) - 1)
    statuses = [edge.target for edge in EDGES if edge.relation == "当前状态"]
    print("项目状态计数:", dict(Counter(statuses)))
    for name, members in COMMUNITIES:
        print(f"社区{name}: 成员={sorted(members)}；内部关系数={community_edge_counts()[name]}")
    print("边界: 同一负责人不证明导致延期；已登记状态的两个项目中一个延期、一个正常；甲项目状态未知。")


if __name__ == "__main__":
    main()
