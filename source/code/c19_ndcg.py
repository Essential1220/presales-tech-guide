# 1.9 的两个口径：现在的排法 vs 把命中提到最前，看哪些指标动、哪些不动
import numpy as np
liked = {"A", "C"}; N = 4
for name, ranked in [("B A D C E", ["B","A","D","C","E"]), ("A C B D E", ["A","C","B","D","E"])]:
    hits = [1 if it in liked else 0 for it in ranked[:N]]
    dcg  = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(len(liked)))
    print("排序 %-10s hits=%s  精准率=%.2f 召回率=%.2f  各项折扣=%s  DCG=%.3f IDCG=%.3f NDCG=%.3f" % (
        name, hits, sum(hits)/N, sum(hits)/len(liked),
        [round(1/np.log2(i+2),3) for i in range(N)], dcg, idcg, dcg/idcg))
