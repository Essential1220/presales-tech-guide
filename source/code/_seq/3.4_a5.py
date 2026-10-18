img = np.array([[0, 0, 9, 9]] * 4)        # 左半边全黑、右半边全亮 = 一条竖边
kernel = np.array([[-1, 0, 1]] * 3)       # 每一行都是"右减左"
fmap = [[(img[i:i+3, j:j+3] * kernel).sum() for j in range(2)] for i in range(2)]
