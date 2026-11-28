"""第19篇教学算术：仅标准库、短时CPU、无网络/模型/文件写入/业务动作。

输入均为假设参数或已整理的合成统计，不代表训练、临床试验或生产验证。
None 表示指标未定义或标签尚未成熟，不能当作零风险或满分。
"""
import math
from datetime import timedelta


def _nonnegative(*values):
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("数值必须有限且非负")


def _probability(*values):
    _nonnegative(*values)
    if any(x > 1 for x in values):
        raise ValueError("概率必须位于[0, 1]")


def _count(*values):
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("计数必须为非负整数")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mastery_update(prior, slip, guess, correct, learn=0):
    """单知识点、固定猜测/失误率、无遗忘；学习转移在观察后发生。

    不处理多知识点、抄答案或重复练习依赖，参数不是从学生数据拟合的。
    """
    _probability(prior, slip, guess, learn)
    if type(correct) is not bool:
        raise ValueError("correct必须是布尔值")
    mastered_likelihood = 1 - slip if correct else slip
    unmastered_likelihood = guess if correct else 1 - guess
    observed_probability = (prior * mastered_likelihood
                            + (1 - prior) * unmastered_likelihood)
    if observed_probability == 0:
        raise ValueError("该观察在给定参数下不可能，不能更新")
    posterior = prior * mastered_likelihood / observed_probability
    next_mastery = posterior + (1 - posterior) * learn
    return {"posterior": posterior, "next_mastery": next_mastery,
            "next_correct": next_mastery * (1 - slip) + (1 - next_mastery) * guess}


def feature_visible(event_at, available_at, cutoff):
    """同一时钟上的事件时间与入库可用时间均不得晚于决策截点。"""
    if available_at < event_at:
        raise ValueError("本例入库时间不得早于事件时间")
    return event_at <= cutoff and available_at <= cutoff


def credit_label(start, observed_through, default_on=None, horizon_days=365):
    """完整批次示例：仅纳入(start, start+365日]窗口已成熟且记录完整的贷款。

    default_on是按事先约定违约定义确认的日期；None是未发现违约。
    不是生存分析；提前结清、失访及标签确认延迟须在真实项目另行建模。
    """
    if type(horizon_days) is not int or horizon_days <= 0 or observed_through < start:
        raise ValueError("观察日期和窗口长度无效")
    if default_on is not None and not start < default_on <= observed_through:
        raise ValueError("违约日期须在放款后且不晚于已观察日期")
    end = start + timedelta(days=horizon_days)
    if observed_through < end:
        return None
    return int(default_on is not None and default_on <= end)


def expected_credit_loss(pd, lgd, ead):
    """固定同一期间风险参数下的PD×LGD×EAD简化期望损失，非会计拨备模型。"""
    _probability(pd, lgd)
    _nonnegative(ead)
    return pd * lgd * ead


def error_cost(fn, fp, cost_fn, cost_fp, overhead=0):
    """已发生的漏报/误报统计乘以假设单次成本，再加独立运营开销。"""
    _count(fn, fp)
    _nonnegative(cost_fn, cost_fp, overhead)
    return fn * cost_fn + fp * cost_fp + overhead


def confusion_metrics(tp, fp, fn, tn):
    _count(tp, fp, fn, tn)
    return {"sensitivity": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp),
            "ppv": _ratio(tp, tp + fp)}


def maintenance_metrics(leads, false_alarms, device_days, min_lead=2, max_lead=24):
    """输入先经人工按设备、同类故障匹配和告警合并；每个故障一个提前量。

    leads中None是未报，1小时等无有效提前量的报警仍算未及时发现。
    false_alarms只含已复核的正常工况误报事件，不含真实故障的迟报。
    本函数只复核分母和提前量边界，不实现事件归并或自动控制。
    """
    _count(false_alarms)
    _nonnegative(device_days, min_lead, max_lead)
    if device_days == 0 or min_lead > max_lead:
        raise ValueError("暴露设备日须为正，提前量区间不得倒置")
    leads = tuple(leads)
    _nonnegative(*(lead for lead in leads if lead is not None))
    valid = tuple(lead for lead in leads if lead is not None
                  and min_lead <= lead <= max_lead)
    return {"actionable_events": len(valid), "event_recall": _ratio(len(valid), len(leads)),
            "valid_leads": valid, "false_alarms_per_device_day": false_alarms / device_days}


def zero_event_upper(n, confidence=.95):
    """独立同分布二项试验中0次事件的单侧精确上界，不适用于相关采样点。"""
    _count(n)
    _probability(confidence)
    if n == 0 or not 0 < confidence < 1:
        raise ValueError("样本数须为正，置信水平须严格位于0和1之间")
    return -math.expm1(math.log1p(-confidence) / n)


def forecast_errors(actual, forecast, train, season=1):
    """非负销量示例；MASE尺度只用训练序列，season是事先约定的季节周期。"""
    actual, forecast, train = tuple(actual), tuple(forecast), tuple(train)
    if not actual or len(actual) != len(forecast):
        raise ValueError("测试实际值与预测值须非空且等长")
    if type(season) is not int or not 0 < season < len(train):
        raise ValueError("训练长度须大于正整数季节周期")
    _nonnegative(*actual, *forecast, *train)
    absolute_error = sum(abs(y - prediction) for y, prediction in zip(actual, forecast))
    mae = absolute_error / len(actual)
    scale = sum(abs(train[i] - train[i - season])
                for i in range(season, len(train))) / (len(train) - season)
    return {"mae": mae, "wape": _ratio(absolute_error, sum(actual)),
            "mase": _ratio(mae, scale)}


def inventory_cost(quantity, scenarios, shortage_cost, overage_cost):
    """单周期、零期初库存、到货及时、无最小订货量的假设损失枚举。"""
    _nonnegative(quantity, shortage_cost, overage_cost)
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("需求分布不得为空")
    for demand, probability in scenarios:
        _nonnegative(demand)
        _probability(probability)
    if not math.isclose(sum(p for _, p in scenarios), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("情景概率之和必须为1")
    return sum(p * (max(demand - quantity, 0) * shortage_cost
                    + max(quantity - demand, 0) * overage_cost)
               for demand, p in scenarios)


def eligible_policies(records, region, item, service_date, knowledge_at):
    """合成政策元数据过滤：[effective, expires)，另核发布/入库时间。

    service_date是拟办日期，knowledge_at是答复当时系统可用的知识截点。
    返回所有有效候选，重叠版本交给人工判断，不按相似分数静默选一份。
    不实现真实法律适用判断、权限系统、检索或文本生成。
    """
    eligible = []
    for record in records:
        end = record["expires"]
        if end is not None and end <= record["effective"]:
            raise ValueError("政策失效日期须晚于生效日期")
        if record["ingested"] < record["published"]:
            raise ValueError("本例入库时间不得早于公开发布时间")
        if (record["region"] == region and record["item"] == item
                and record["published"] <= knowledge_at
                and record["ingested"] <= knowledge_at
                and record["effective"] <= service_date
                and (end is None or service_date < end)):
            eligible.append(record)
    return eligible


def answer_metrics(total, answered, wrong, transferred):
    """最终状态互斥：已答或转人工；wrong是已答中的错答子集。"""
    _count(total, answered, wrong, transferred)
    if answered + transferred != total or wrong > answered:
        raise ValueError("最终状态总数或错答子集不一致")
    return {"coverage": _ratio(answered, total),
            "answered_accuracy": _ratio(answered - wrong, answered),
            "overall_wrong_rate": _ratio(wrong, total)}


if __name__ == "__main__":
    print("合成教学算例；不是生产效果、临床证据或投资建议。")
    print("教育：", mastery_update(.4, .1, .2, False, .1))
    print("金融：预期损失", expected_credit_loss(.02, .6, 100000),
          "；两阈值错判成本", error_cost(5, 45, 20000, 1000),
          error_cost(2, 196, 20000, 1000))
    print("制造：", maintenance_metrics([12, 1, None], 5, 20))
    print("医疗：", confusion_metrics(90, 990, 10, 8910),
          "；100例零漏诊的单侧95%上界", zero_event_upper(100))
    print("零售：", forecast_errors([0, 10, 20], [2, 8, 15], [8, 10, 12, 10]),
          "；订10/20/30件成本", [inventory_cost(q, [(10, .2), (20, .5), (30, .3)], 8, 2)
                               for q in (10, 20, 30)])
    print("政务：", answer_metrics(100, 80, 4, 20))
