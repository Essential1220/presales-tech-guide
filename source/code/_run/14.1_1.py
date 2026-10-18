DOCS = {
    "d1": {"title": "报销制度", "tags": ["报销", "流程", "OA"], "acl": {"all"}},
    "d2": {"title": "部门预算", "tags": ["预算", "市场部", "8000万"], "acl": {"财务", "市场部"}},
    "d3": {"title": "裁员名单", "tags": ["裁员", "名单"], "acl": {"HR", "高管"}},
}

def visible(user_groups, acl):
    return "all" in acl or bool(user_groups & acl)

def score(q, doc):
    return sum(1 for t in doc["tags"] if t in q)      # 真实系统里这是向量余弦，见 6.2

def retrieve(q, user_groups, top_k=1, mode="pre"):
    items = [(i, d) for i, d in DOCS.items() if mode == "post" or visible(user_groups, d["acl"])]
    ranked = sorted(items, key=lambda x: -score(q, x[1]))[:top_k]      # 先取前 top_k
    if mode == "post":
        ranked = [(i, d) for i, d in ranked if visible(user_groups, d["acl"])]  # 再按权限扔
    return [(i, d["title"]) for i, d in ranked]

for q in ("报销要走什么流程", "市场部的预算是多少"):
    for name, groups in (("普通员工", {"员工"}), ("财务", {"财务"}), ("高管", {"高管", "财务"})):
        pre = retrieve(q, groups, mode="pre")
        post = retrieve(q, groups, mode="post")
        tag = "" if pre == post else "   ← 两种模式给出不同结果"
        print(f"问「{q}」 {name:5s} 检索前过滤={str(pre):26s} 检索后裁剪={str(post):20s}{tag}")
    print()
