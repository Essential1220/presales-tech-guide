import math


def cross_correlate(image, kernel):
    """步长 1、无填充的滑窗互相关：不翻转卷积核。"""
    height, width = len(kernel), len(kernel[0])
    return [
        [sum(image[i + r][j + c] * kernel[r][c]
             for r in range(height) for c in range(width))
         for j in range(len(image[0]) - width + 1)]
        for i in range(len(image) - height + 1)
    ]


def max_pool_2x2(image):
    """2×2 窗口、步长 2；输入高宽须为偶数。"""
    return [
        [max(image[i + r][j + c] for r in range(2) for c in range(2))
         for j in range(0, len(image[0]), 2)]
        for i in range(0, len(image), 2)
    ]


def rnn_states(inputs, w_x=1.0, w_h=0.5, initial=0.0):
    """返回 h_t = tanh(w_x*x_t + w_h*h_(t-1)) 的各步状态。"""
    states = []
    h = initial
    for value in inputs:
        h = math.tanh(w_x * value + w_h * h)
        states.append(h)
    return states


def softmax(scores):
    """自然底数 softmax；减最大值避免指数溢出，允许 -inf 掩码。"""
    maximum = max(scores)
    exponents = [math.exp(score - maximum) for score in scores]
    total = sum(exponents)
    return [value / total for value in exponents]


def self_attention(vectors, scaled=True, causal=False):
    """Q=K=V；返回 (权重矩阵, 新向量矩阵)，可除以 sqrt(d_k)。"""
    dimension = len(vectors[0])
    divisor = math.sqrt(dimension) if scaled else 1.0
    weights, outputs = [], []
    for i, query in enumerate(vectors):
        scores = [
            -math.inf if causal and j > i else
            sum(q * k for q, k in zip(query, key)) / divisor
            for j, key in enumerate(vectors)
        ]
        row = softmax(scores)
        weights.append(row)
        outputs.append([sum(weight * value[d] for weight, value in zip(row, vectors))
                        for d in range(dimension)])
    return weights, outputs


def main():
    image = [[0, 0, 9, 9] for _ in range(4)]
    kernel = [[-1, 0, 1] for _ in range(3)]
    print("Cross-correlation (no kernel flip):", cross_correlate(image, kernel))
    pool_input = [[1, 4, 2, 5], [3, 2, 1, 0], [6, 0, 1, 3], [2, 1, 2, 0]]
    print("2x2 max pooling (stride 2):", max_pool_2x2(pool_input))
    for step, state in enumerate(rnn_states([1, 0, 0]), 1):
        print(f"h{step} = {state:.8f}")
    print(f"Repeated factors: 0.5^20={0.5 ** 20:.10f}, "
          f"1.5^20={1.5 ** 20:.5f}, 0.9^20={0.9 ** 20:.8f}")
    vectors = [[1, 0], [0, 1], [1, 1]]
    for scaled, label in [(False, "unscaled base e"), (True, "scaled sqrt(2), base e")]:
        weights, outputs = self_attention(vectors, scaled=scaled)
        print(f"Attention ({label}), token 3 weights:", [f"{w:.5f}" for w in weights[2]])
        print("Token 3 new vector:", [f"{v:.5f}" for v in outputs[2]])
    weights, _ = self_attention(vectors, causal=True)
    print("Causal scaled attention weights:", weights)


if __name__ == "__main__":
    main()
