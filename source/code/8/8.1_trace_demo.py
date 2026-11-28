"""固定脚本演示：普通调用、固定工作流与 Agent 轨迹的区别。

不调用模型或网络。价格、预算和轨迹都是教学数据，运行结果只验证控制流程。
在仓库根目录执行：python source/code/8/8.1_trace_demo.py
"""

import json
import math

PRODUCT_ID = "A-100"
PRODUCT_PRICE = 1200
BUDGET = 1000
PRODUCT = {
    "product_id": PRODUCT_ID,
    "price": PRODUCT_PRICE,
    "currency": "CNY",
    "source": "本地产品表",
}


def plain_call():
    """只拿到问题，没有读取产品表的工具。"""
    return "无法核对：当前上下文没有产品价格。"


def fixed_workflow():
    """顺序固定：读表、比较、输出；不根据新观察改步骤。"""
    price = PRODUCT["price"]
    return f"{PRODUCT_ID} 报价 {price} 元，超过预算 {BUDGET} 元，差额 {price - BUDGET} 元。"


def read_product(product_id):
    """模拟一个只读工具；调用标识由调用方保存。"""
    if product_id != PRODUCT_ID:
        return {"ok": False, "error": "product_not_found"}
    return {"ok": True, "data": dict(PRODUCT)}


def compare_budget(price, budget):
    """精确比较交给程序，不让语言模型做减法。"""
    return {"over_budget": price > budget, "difference": price - budget}


def format_answer(price, budget):
    relation = "超过预算" if price > budget else "未超过预算"
    return f"{PRODUCT_ID} 报价 {price} 元，{relation} {budget} 元，差额 {price - budget} 元。"


def verify_answer(answer, comparison, price=PRODUCT_PRICE, budget=BUDGET):
    """宿主按观察值与比较结果验收，不把 completed 声明当证据。"""
    expected_comparison = {"over_budget": price > budget, "difference": price - budget}
    return answer == format_answer(price, budget) and comparison == expected_comparison


def agent_trace():
    """用预设决策器演示观察、计划、行动、记忆与停止。"""
    trace = []
    memory = {"goal": "核对报价是否超过预算", "budget": BUDGET, "facts": []}

    trace.append({"step": "观察", "content": {"已知": memory["budget"], "未知": "产品价格"}})
    trace.append({"step": "计划", "content": "先读取产品价格，再按预算比较"})
    trace.append({
        "step": "行动",
        "call_id": "call-1",
        "tool": "read_product",
        "arguments": {"product_id": PRODUCT_ID},
    })
    observation = read_product(PRODUCT_ID)
    trace.append({"step": "观察工具结果", "call_id": "call-1", "content": observation})
    if not observation["ok"]:
        trace.append({"step": "停止", "status": "needs_information"})
        return trace, memory

    product = observation.get("data")
    price = product.get("price") if isinstance(product, dict) else None
    try:
        finite_price = math.isfinite(price)
    except (TypeError, OverflowError):
        finite_price = False
    if (not isinstance(product, dict) or product.get("product_id") != PRODUCT_ID
            or product.get("currency") != "CNY" or not product.get("source")
            or isinstance(price, bool) or not isinstance(price, (int, float))
            or not finite_price or price < 0):
        trace.append({"step": "停止", "status": "validation_failed", "reason": "invalid_product_evidence"})
        return trace, memory
    memory["facts"].append({"source": product["source"], "price": price})
    trace.append({"step": "更新工作记忆", "content": json.loads(json.dumps(memory, ensure_ascii=False))})
    trace.append({
        "step": "行动",
        "call_id": "call-2",
        "tool": "compare_budget",
        "arguments": {"price": price, "budget": BUDGET},
    })
    comparison = compare_budget(price, BUDGET)
    trace.append({"step": "观察工具结果", "call_id": "call-2", "content": comparison})
    answer = format_answer(price, BUDGET)
    accepted = verify_answer(answer, comparison, price=price)
    trace.append({
        "step": "验收并停止",
        "status": "completed" if accepted else "validation_failed",
        "answer": answer,
        "验收通过": accepted,
    })
    return trace, memory


def main():
    trace, memory = agent_trace()
    result = {
        "普通模型调用": plain_call(),
        "固定工作流": fixed_workflow(),
        "Agent 轨迹": trace,
        "最终工作记忆": memory,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
