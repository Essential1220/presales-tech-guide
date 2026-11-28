"""2.19：固定基模型，在独立数据上校准，最后一次性评估。

运行：python -B source/code/2/c219_calibration.py
需要 NumPy、scikit-learn >= 1.6（FrozenEstimator）；不联网、不保存模型。
合成数据只用于说明流程，不是业务效果承诺，不在测试集上选方法或阈值。
"""
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def reliability_bins(y, probabilities):
    """固定四个等宽箱，最后一箱包含 1；空箱保留计数，不伪造均值。"""
    rows = []
    edges = np.linspace(0, 1, 5)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probabilities >= lo) & ((probabilities < hi) |
                                       ((hi == 1) & (probabilities == 1)))
        count = int(mask.sum())
        rows.append({"lo": float(lo), "hi": float(hi), "count": count,
                     "mean": float(probabilities[mask].mean()) if count else None,
                     "observed": float(y[mask].mean()) if count else None})
    return rows


def run_experiment():
    X, y = make_classification(
        n_samples=2400, n_features=12, n_informative=5, n_redundant=2,
        weights=[.85, .15], flip_y=.03, class_sep=1.2, random_state=7)
    dev_ids, test_ids = train_test_split(np.arange(len(y)), test_size=600,
                                        stratify=y, random_state=19)
    train_ids, cal_ids = train_test_split(dev_ids, test_size=600,
                                         stratify=y[dev_ids], random_state=23)
    base = make_pipeline(StandardScaler(),
                         LinearSVC(C=1, dual=False, max_iter=5000, random_state=0))
    base.fit(X[train_ids], y[train_ids])
    coef_before = base.named_steps["linearsvc"].coef_.copy()
    # 冻结包括 StandardScaler 在内的整条 Pipeline，不在校准集重训任何一步。
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    calibrated.fit(X[cal_ids], y[cal_ids])

    # 错误示范也只用训练分数的范围；测试分数超界时裁剪，不读取测试标签。
    train_scores = base.decision_function(X[train_ids])
    scores = base.decision_function(X[test_ids])
    lo, hi = train_scores.min(), train_scores.max()
    naive_range = np.clip((scores-lo)/(hi-lo), 0, 1)
    probabilities = {"naive_range": naive_range,
                     "sigmoid": calibrated.predict_proba(X[test_ids])[:, 1]}
    reports = {}
    for name, p in probabilities.items():
        reports[name] = {"brier": float(brier_score_loss(y[test_ids], p)),
                         "log_loss": float(log_loss(y[test_ids], p)),
                         "auc": float(roc_auc_score(y[test_ids], p)),
                         "bins": reliability_bins(y[test_ids], p)}
    return {"X": X, "y": y, "train_ids": train_ids, "cal_ids": cal_ids,
            "test_ids": test_ids, "base": base, "calibrated": calibrated,
            "coef_before": coef_before, "probabilities": probabilities, "reports": reports}


def main():
    result = run_experiment()
    print(f"scikit-learn {sklearn.__version__}；训练 A=1200、校准 B=600、最终测试 C=600")
    print("A 内拟合标准化与 LinearSVC；B 只拟合 Sigmoid；C 只报告，不选参。")
    for key, label in (("naive_range", "训练范围硬压分数（不是校准）"),
                       ("sigmoid", "独立 Sigmoid 校准")):
        report = result["reports"][key]
        print(f"\n{label}：Brier={report['brier']:.6f}，"
              f"log loss={report['log_loss']:.6f}，AUC={report['auc']:.6f}")
        for row in report["bins"]:
            bracket = "]" if row["hi"] == 1 else ")"
            prefix = f"  [{row['lo']:.2f}, {row['hi']:.2f}{bracket} n={row['count']:3d}"
            if row["count"]:
                print(f"{prefix} 预测均值={row['mean']:.6f} 正类占比={row['observed']:.6f}")
            else:
                print(f"{prefix} 空箱，无均值")
    print("\n只说明本次固定数据与配置；Brier 不是纯校准指标，分箱比例有抽样误差。")


if __name__ == "__main__":
    main()
