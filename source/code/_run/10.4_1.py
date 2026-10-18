import re, json, hashlib

raw = [
    {"q": "  报销流程是什么？ ", "a": "在 OA 提交，领导审批后 3 个工作日打款。"},
    {"q": "报销流程是什么？", "a": "在 OA 提交，领导审批后 3 个工作日打款。"},   # 重复
    {"q": "我的工号 10086 能报多少", "a": "按职级报销，P7 每月 2000 元额度。"},  # 含个人信息
    {"q": "", "a": "我不知道"},                                             # 空问题
    {"q": "年假几天", "a": "啊这个问题吧，其实呢，嗯，看情况……"},             # 无效回答
]

def clean(samples):
    seen, out = set(), []
    for s in samples:
        q, a = s["q"].strip(), s["a"].strip()
        if not q or len(a) < 5:                      # ① 过滤空/过短
            continue
        q = re.sub(r"工号\s*\d+", "工号 XXX", q)      # ② 脱敏：ID/手机号/身份证
        key = hashlib.md5((q + a).encode()).hexdigest()
        if key in seen:                              # ③ 去重
            continue
        seen.add(key)
        out.append({"messages": [{"role": "user", "content": q},          # ④ 统一格式
                                {"role": "assistant", "content": a}]})
    return out

cleaned = clean(raw)
print(f"{len(raw)} 条 → 清洗后 {len(cleaned)} 条")
print(json.dumps(cleaned[0], ensure_ascii=False, indent=1))
# 建议留存清洗日志：删了什么、为什么删——合规审计和复盘都要用
