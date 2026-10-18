dcg  = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
idcg = sum(1 / np.log2(i + 2) for i in range(len(liked)))   # 理想排法：命中的全在最前
print(f"DCG={dcg:.3f}  IDCG={idcg:.3f}  NDCG={dcg/idcg:.3f}")
