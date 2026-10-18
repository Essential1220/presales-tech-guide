import re

PATTERNS = [
    (r"1[3-9]\d{9}",                    lambda m: m.group()[:3] + "****" + m.group()[-4:]),  # 手机号
    (r"\d{17}[\dXx]",                  lambda m: m.group()[:6] + "********" + m.group()[-4:]),  # 身份证
    (r"(?<=账号)\d{8,}",               lambda m: "****" + m.group()[-4:]),                 # 账号
    (r"[\w.+-]+@[\w-]+\.[\w.]+",     lambda m: m.group()[0] + "***@" + m.group().split("@")[1]),  # 邮箱
]

def mask(text: str) -> str:
    for pattern, repl in PATTERNS:
        text = re.sub(pattern, repl, text)
    return text

log_line = "用户 13812345678，身份证 110105199001011234，账号 6222021234567890 申请提额"
print("脱敏前:", log_line)
print("脱敏后:", mask(log_line))
# 脱敏后的文本才允许进：日志、模型提示词、测试数据、外包开发环境
# 三条红线（对应 19.2 数据安全）：
# ① 原始数据不出生产域 ② 模型输入默认脱敏 ③ 全链路留审计日志
# 上线前让客户的安全部门跑一遍这段——比十页安全白皮书有效
