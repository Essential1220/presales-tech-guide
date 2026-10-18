    for k in range(K):
        centers[k] = X[labels == k].mean(axis=0)             # 中心挪到簇的均值

for k in range(K):
    print(f"客群{k}: 中心={centers[k].round(1)}  成员={X[labels==k].tolist()}")
# 没有一个标签，客户自动分成高价值/中频/低频三群——这就是"无监督"
