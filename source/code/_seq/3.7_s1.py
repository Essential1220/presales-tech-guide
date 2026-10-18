import numpy as np

img = np.array([[3,0,1,2,7],
                [1,5,8,9,3],
                [2,7,2,5,1],
                [0,1,3,1,7],
                [4,2,1,6,2]], dtype=float)
kernel = np.array([[-1,0,1],
                   [-1,0,1],
                   [-1,0,1]], dtype=float)   # 竖直边缘检测核

H, W, K, P, S = 5, 5, 3, 0, 1
H_out, W_out = (H + 2*P - K)//S + 1, (W + 2*P - K)//S + 1   # 尺寸公式
out = np.zeros((H_out, W_out))
for i in range(H_out):
    for j in range(W_out):
        out[i, j] = (img[i:i+K, j:j+K] * kernel).sum()      # 逐项乘加

hand = (img[0:3, 0:3] * kernel).sum()
print('左上角窗口手算: (-1)*3+0*0+1*1 + (-1)*1+0*5+1*8 + (-1)*2+0*7+1*2 =', hand)
print(out)
