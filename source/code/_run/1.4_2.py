threshold = 60.0                             # 信用评分的分档线
for score in (72.5, 55.0):
    verdict = "合格" if score >= threshold else "不合格"
    print(f"② 评分 {score} 与阈值 {threshold} 比 → {verdict}")


def age_band(age):
    """两刀切三档：连续年龄变成三个类别，这就是回归转多分类"""
    if age < 18:
        return "未成年"
    elif age < 60:
        return "成年"
    else:
        return "老年"


for age in (12.0, 35.6, 67.0):
    print(f"③ 年龄 {age} → {age_band(age)}")
