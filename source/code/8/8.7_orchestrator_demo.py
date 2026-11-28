"""有界编排器：分发两个子任务、处理一次瞬时失败、汇总并验收。

不调用模型或网络。失败与恢复均由固定脚本模拟，重点验证轮数上限和状态流转。
在仓库根目录执行：python source/code/8/8.7_orchestrator_demo.py
"""

import json

TASK_INPUTS = {
    "A": {"topic": "库存", "expected": "库存充足"},
    "B": {"topic": "交付", "expected": "交付正常"},
}


def run_worker(task_id, attempt, failure_state):
    """模拟子 Agent；A 首次瞬时失败，重试成功后返回结果。"""
    failure_state["attempts"][task_id] = attempt
    if task_id == "A" and attempt == 1:
        return {"ok": False, "error": "temporary_failure", "retryable": True}
    return {"ok": True, "task_id": task_id, "result": TASK_INPUTS[task_id]["expected"]}


class Orchestrator:
    def __init__(self, max_rounds=3, max_retries=1):
        if (not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 1
                or not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0):
            raise ValueError("轮数上限必须为正整数，重试上限必须为非负整数")
        self.max_rounds = max_rounds
        self.max_retries = max_retries

    def run(self):
        state = "分发"
        pending = list(TASK_INPUTS)
        results = {}
        attempts = {task_id: 0 for task_id in TASK_INPUTS}
        trace = []
        status = "running"
        stop_reason = None

        for round_number in range(1, self.max_rounds + 1):
            entry = {"轮次": round_number, "状态": state, "待处理": list(pending), "已有结果": dict(results)}
            if state in ("分发", "重试"):
                observations = {}
                entry["子任务观察" if state == "分发" else "重试观察"] = observations
                for task_id in pending:
                    attempts[task_id] += 1
                    observation = run_worker(task_id, attempts[task_id], {"attempts": attempts})
                    observations[task_id] = observation
                    if observation["ok"]:
                        results[task_id] = observation["result"]
                    elif observation.get("retryable") and attempts[task_id] <= self.max_retries:
                        observation["下一步"] = "保留任务，下一轮重试"
                    else:
                        observation["下一步"] = "标记失败并停止"
                        status = "worker_failed"
                        stop_reason = ("worker_retry_limit_reached" if observation.get("retryable")
                                       else "non_retryable_worker_failure")
                        break  # 上游不可恢复失败后，不继续分发其余任务。
                pending = [task_id for task_id in pending if task_id not in results]
                state = "失败" if status != "running" else ("汇总" if not pending else "重试")
            elif state == "汇总":
                expected = {task_id: data["expected"] for task_id, data in TASK_INPUTS.items()}
                accepted = results == expected
                entry["验收"] = {"期望": expected, "实际": dict(results), "通过": accepted}
                if accepted:
                    status = "completed"
                    stop_reason = "all_outputs_verified"
                    state = "完成"
                else:
                    status = "validation_failed"
                    stop_reason = "aggregate_validation_failed"
                    state = "失败"
            else:
                raise RuntimeError(f"未知状态：{state}")
            trace.append(entry)
            if status != "running":
                break
            if round_number == self.max_rounds:
                status = "max_steps_reached"
                stop_reason = "max_rounds_reached"
                state = "预算耗尽"

        return {
            "状态": state,
            "终止状态": status,
            "停止原因": stop_reason,
            "轮次": len(trace),
            "各子任务尝试次数": attempts,
            "结果": results,
            "轨迹": trace,
        }


def main():
    result = {
        "完整运行": Orchestrator(max_rounds=3, max_retries=1).run(),
        "限制为一轮": Orchestrator(max_rounds=1, max_retries=1).run(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
