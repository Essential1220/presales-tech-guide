def _forward(weights, x, use_relu):
    w1, w2, w3 = weights
    z1 = w1 * x
    a1 = max(z1, 0.0) if use_relu else z1
    z2 = w2 * a1
    a2 = max(z2, 0.0) if use_relu else z2
    return z1, a1, z2, a2, w3 * a2


def forward_loss(weights, x, target, use_relu=True):
    """两层隐藏激活、线性输出；返回平方误差 (prediction-target)^2。"""
    prediction = _forward(weights, x, use_relu)[-1]
    return (prediction - target) ** 2


def manual_grad(weights, x, target, use_relu=True):
    """返回 (dL/dw1, dL/dw2, dL/dw3)；ReLU 在零点取导数 0。"""
    _, w2, w3 = weights
    z1, a1, z2, a2, prediction = _forward(weights, x, use_relu)
    gate1 = 1.0 if not use_relu or z1 > 0 else 0.0
    gate2 = 1.0 if not use_relu or z2 > 0 else 0.0
    d_prediction = 2 * (prediction - target)
    d_z2 = d_prediction * w3 * gate2
    return d_z2 * w2 * gate1 * x, d_z2 * a1, d_prediction * a2


def numeric_gradient(weights, x, target, use_relu=True, epsilon=1e-4):
    """中心差分对账；应远离 ReLU 不可导点，epsilon 须为正。"""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    gradient = []
    for i in range(3):
        up, down = list(weights), list(weights)
        up[i] += epsilon
        down[i] -= epsilon
        gradient.append((forward_loss(up, x, target, use_relu) -
                         forward_loss(down, x, target, use_relu)) / (2 * epsilon))
    return tuple(gradient)


def sgd_step(weights, gradient, learning_rate):
    """返回一次 SGD 更新后的权重，不修改输入。"""
    return tuple(weight - learning_rate * grad for weight, grad in zip(weights, gradient))


def main():
    weights, x, target = (2.0, 3.0, -1.0), 1.0, 0.0
    manual = manual_grad(weights, x, target)
    numeric = numeric_gradient(weights, x, target)
    print("Before: weights=", weights, "loss=", forward_loss(weights, x, target))
    print("Manual gradient:", manual)
    print("Central-difference gradient:", numeric)
    print(f"Maximum gradient difference: {max(abs(a - b) for a, b in zip(manual, numeric)):.10g}")
    for rate in (0.1, 0.01):
        updated = sgd_step(weights, manual, rate)
        z1, a1, _, a2, prediction = _forward(updated, x, True)
        print(f"lr={rate}: weights={updated}, act1={a1:.5f}, act2={a2:.5f}, "
              f"prediction={prediction:.8f}, loss={forward_loss(updated, x, target):.8f}")
        if z1 <= 0:
            print("First ReLU inactive: output is 0; matching target 0 is not evidence of general learning.")
    print("Changed target=5, weights=(1, 2, -1): gradient=", manual_grad((1, 2, -1), 1, 5))


if __name__ == "__main__":
    main()
