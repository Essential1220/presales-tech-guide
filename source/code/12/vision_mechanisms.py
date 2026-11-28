"""第 12.2 节离线核验：ViT 形状、CLIP 对比损失与 DDPM 前向过程。

只使用 Python 标准库。示例向量、缩放系数和噪声日程均为教学假设，
不是任何预训练模型的实测参数。
"""

from __future__ import annotations

import json
import math
from typing import Sequence


Vector = Sequence[float]


def _finite_vector(vector: Vector) -> tuple[float, ...]:
    values = tuple(float(value) for value in vector)
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("向量必须非空且只含有限数值")
    return values


def l2_normalize(vector: Vector) -> tuple[float, ...]:
    values = _finite_vector(vector)
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        raise ValueError("零向量不能做 L2 归一化")
    return tuple(value / norm for value in values)


def vit_layout(
    height: int = 224,
    width: int = 224,
    patch_size: int = 16,
    channels: int = 3,
    model_width: int = 768,
    with_class_token: bool = True,
) -> dict[str, int | bool]:
    dimensions = (height, width, patch_size, channels, model_width)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in dimensions):
        raise ValueError("尺寸必须是正整数")
    if height % patch_size or width % patch_size:
        raise ValueError("经典 ViT 示例要求图片边长能被 patch 边长整除")
    grid_height = height // patch_size
    grid_width = width // patch_size
    patches = grid_height * grid_width
    values_per_patch = patch_size * patch_size * channels
    sequence_length = patches + int(with_class_token)
    return {
        "grid_height": grid_height,
        "grid_width": grid_width,
        "patches": patches,
        "values_per_patch": values_per_patch,
        "sequence_length": sequence_length,
        "projected_shape": [sequence_length, model_width],
        "attention_entries": sequence_length * sequence_length,
        # 单层 Q、K、V、输出投影的乘加次数近似，不含偏置、MLP 和多头拆分开销。
        "qkvo_multiply_adds": 4 * sequence_length * model_width * model_width,
        "with_class_token": with_class_token,
    }


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits or any(not math.isfinite(value) for value in logits):
        raise ValueError("logits 必须非空且为有限数值")
    maximum = max(logits)
    weights = [math.exp(value - maximum) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def clip_contrastive(
    image_vectors: Sequence[Vector],
    text_vectors: Sequence[Vector],
    scale: float = 2.0,
) -> dict[str, object]:
    """按 CLIP 原论文的对角线正例计算双向交叉熵。

    scale 是 logits 的乘数，等价于 1 / temperature。原论文会学习这个参数；
    这里固定为 2.0，便于手算。N=1 时没有批内负例，不能形成有效对比任务。
    """

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale 必须是有限正数")
    if len(image_vectors) != len(text_vectors) or len(image_vectors) < 2:
        raise ValueError("本教学示例要求至少两对一一匹配的图文")
    images = [l2_normalize(vector) for vector in image_vectors]
    texts = [l2_normalize(vector) for vector in text_vectors]
    if any(len(image) != len(texts[0]) for image in images):
        raise ValueError("所有向量维度必须一致")
    if any(len(text) != len(texts[0]) for text in texts):
        raise ValueError("所有向量维度必须一致")
    count = len(images)
    cosine = [[sum(a * b for a, b in zip(image, text)) for text in texts]
              for image in images]
    logits = [[scale * value for value in row] for row in cosine]
    image_to_text = [_softmax(row) for row in logits]
    text_to_image = [_softmax([logits[row][column] for row in range(count)])
                     for column in range(count)]
    image_loss = -sum(math.log(image_to_text[index][index])
                      for index in range(count)) / count
    text_loss = -sum(math.log(text_to_image[index][index])
                     for index in range(count)) / count
    return {
        "batch_size": count,
        "scale": scale,
        "cosine": cosine,
        "image_to_text_probabilities": image_to_text,
        "text_to_image_probabilities": text_to_image,
        "image_to_text_loss": image_loss,
        "text_to_image_loss": text_loss,
        "symmetric_loss": (image_loss + text_loss) / 2,
    }


def ddpm_forward(x0: float, epsilon: float, alpha_bar: float) -> dict[str, float]:
    """DDPM 闭式前向过程 q(x_t|x_0)。"""

    if not all(math.isfinite(value) for value in (x0, epsilon, alpha_bar)):
        raise ValueError("输入必须为有限数值")
    if not 0 < alpha_bar < 1:
        raise ValueError("alpha_bar 必须位于 (0, 1)")
    x_t = math.sqrt(alpha_bar) * x0 + math.sqrt(1 - alpha_bar) * epsilon
    return {"x0": x0, "epsilon": epsilon, "alpha_bar": alpha_bar, "x_t": x_t}


def ddpm_reverse_mean(
    x_t: float,
    epsilon_prediction: float,
    alpha_t: float,
    alpha_bar_t: float,
    noise: float = 0.0,
) -> dict[str, float]:
    """DDPM 原论文 Algorithm 2 的一步反向均值更新。"""

    values = (x_t, epsilon_prediction, alpha_t, alpha_bar_t, noise)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("输入必须为有限数值")
    if not 0 < alpha_bar_t <= alpha_t < 1:
        raise ValueError("应满足 0 < alpha_bar_t <= alpha_t < 1")
    beta_t = 1 - alpha_t
    mean = (x_t - beta_t / math.sqrt(1 - alpha_bar_t) * epsilon_prediction) / math.sqrt(alpha_t)
    # 本教学示例把反向方差取 beta_t；原论文也讨论后验方差等其它选择。
    x_previous = mean + math.sqrt(beta_t) * noise
    return {
        "x_t": x_t,
        "epsilon_prediction": epsilon_prediction,
        "alpha_t": alpha_t,
        "alpha_bar_t": alpha_bar_t,
        "reverse_mean": mean,
        "x_previous": x_previous,
    }


def latent_positions(side: int = 512, downscale_factor: int = 8) -> dict[str, int]:
    if side <= 0 or downscale_factor <= 0 or side % downscale_factor:
        raise ValueError("side 必须能被 downscale_factor 整除，且两者为正整数")
    latent_side = side // downscale_factor
    return {
        "image_side": side,
        "image_positions": side * side,
        "latent_side": latent_side,
        "latent_positions": latent_side * latent_side,
    }


def main() -> None:
    base = vit_layout()
    larger = vit_layout(height=448, width=448)
    perfect = clip_contrastive([(1, 0), (0, 1)], [(1, 0), (0, 1)])
    swapped = clip_contrastive([(1, 0), (0, 1)], [(0, 1), (1, 0)])
    forward = ddpm_forward(x0=2.0, epsilon=1.0, alpha_bar=0.75)
    reverse = ddpm_reverse_mean(
        x_t=forward["x_t"], epsilon_prediction=0.5,
        alpha_t=0.9, alpha_bar_t=0.75, noise=0.0,
    )
    output = {
        "vit_224": base,
        "vit_448": larger,
        "attention_entry_ratio_448_over_224": larger["attention_entries"] / base["attention_entries"],
        "clip_perfect": perfect,
        "clip_swapped": swapped,
        "ddpm_forward": forward,
        "ddpm_training_mse_for_prediction_0_5": (1.0 - 0.5) ** 2,
        "ddpm_reverse_example": reverse,
        "latent_512_f8": latent_positions(),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
