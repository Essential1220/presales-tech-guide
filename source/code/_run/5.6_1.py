 import subprocess, json, pathlib
WORKDIR = pathlib.Path("./sandbox")            # AI 只允许改这个目录里的文件

def run_tests():
    p = subprocess.run(["pytest", "-q", "sandbox/tests"],
                       capture_output=True, text=True, timeout=120)
    return p.returncode == 0                    # True = 全部通过

def agent_turn(task, model_call):
    patch = model_call(task)                    # AI 提出代码修改（diff 形式）
    backup = {f: f.read_text() for f in WORKDIR.glob("*.py")}   # 快照
    apply_patch(patch)

    if run_tests():                             # ★ 环境强制检查，不靠 AI 自觉
        print("测试通过，修改保留")
    else:
        for f, content in backup.items():       # 自动回滚
            f.write_text(content)
        print("测试失败，已回滚——AI 犯错也不会污染主干")

# Prompt 时代：在提示词里写"请记得写测试"（AI 可能忘）
# Loop 时代：测试不通过就无法提交（AI 忘不了，因为系统不允许）
# 这就是 5.6 说的"环境比指令更重要"的代码版
