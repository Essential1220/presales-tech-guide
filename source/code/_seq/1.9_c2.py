ranked = ["B", "A", "D", "C", "E"]     # 模型给出的排序
liked  = {"A", "C"}                    # 用户真正喜欢的
N = 4                                  # 只评前 4 条：第 5 位再好也不看
hits = [1 if it in liked else 0 for it in ranked[:N]]      # -> [0, 1, 0, 1]


print(f"Top-{N} 精准率 = {sum(hits)}/{N} = {sum(hits)/N:.2f}")
print(f"Top-{N} 召回率 = {sum(hits)}/{len(liked)} = {sum(hits)/len(liked):.2f}")
