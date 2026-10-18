ranked = ["B", "A", "D", "C", "E"]     # 模型给出的排序
liked  = {"A", "C"}                    # 用户真正喜欢的
N = 4                                  # 只评前 4 条：第 5 位再好也不看
hits = [1 if it in liked else 0 for it in ranked[:N]]      # -> [0, 1, 0, 1]


print(f"Top-{N} 精准率 = {sum(hits)}/{N} = {sum(hits)/N:.2f}")
print(f"Top-{N} 召回率 = {sum(hits)}/{len(liked)} = {sum(hits)/len(liked):.2f}")


dcg  = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
idcg = sum(1 / np.log2(i + 2) for i in range(len(liked)))   # 理想排法：命中的全在最前
print(f"DCG={dcg:.3f}  IDCG={idcg:.3f}  NDCG={dcg/idcg:.3f}")


import numpy as np

ranked = ["B", "A", "D", "C", "E"]     # 模型给出的排序
liked  = {"A", "C"}                    # 用户真正喜欢的
N = 4                                  # 只评前 4 条：第 5 位再好也不看

# 第一段：圈出前 N 个，换成 0/1 数组
hits = [1 if it in liked else 0 for it in ranked[:N]]      # -> [0, 1, 0, 1]

# 第二段：两个分数都是对这个数组求和，只有分母不同
print(f"Top-{N} 精准率 = {sum(hits)}/{N} = {sum(hits)/N:.2f}")
print(f"Top-{N} 召回率 = {sum(hits)}/{len(liked)} = {sum(hits)/len(liked):.2f}")

# 第三段：DCG 给位置打折；IDCG 是同样命中排成理想顺序的分数
dcg  = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
idcg = sum(1 / np.log2(i + 2) for i in range(len(liked)))
print(f"DCG={dcg:.3f}  IDCG={idcg:.3f}  NDCG={dcg/idcg:.3f}")
