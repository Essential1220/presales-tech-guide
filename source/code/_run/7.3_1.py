"""教学数据格式示例：默认仅预览；不训练模型，也不声称方法效果。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

# 制度、金额和产品均为虚构教学素材，不能作为企业真实事实。
sft_samples = [
    {"messages": [
        {"role": "system", "content": "你是虚构公司的制度问答助手。以下制度及金额仅用于教学，不代表真实公司政策。"},
        {"role": "user", "content": "出差住宿标准是多少"},
        {"role": "assistant", "content": "按本教学案例的虚构制度，一线城市每晚不超过 500 元，其他城市不超过 350 元。实际标准请查阅所在公司的现行政策。"},
    ]},
]

# chosen/rejected 是同一个 prompt 下的两个候选回答；偏好取决于标注标准。
dpo_samples = [
    {"prompt": "教学案例：介绍我们的虚构产品。已知设定：面向金融行业的智能客服，支持 7x24 自动应答和工单集成。请依据这些设定作答。",
     "chosen": "按本教学案例的虚构设定，这是一款面向金融行业的智能客服系统，支持 7x24 自动应答和工单集成。",
     "rejected": "我们的产品非常领先，赋能千行百业，打造行业新生态。"},
]


def export_samples(output_dir):
    """仅在显式指定目录导出；任一目标存在则先拒绝，不改动原文件。"""
    output = Path(output_dir)
    targets = [output / 'train_sft.jsonl', output / 'train_dpo.jsonl']
    # 包括断开的符号链接；必须在创建/写入任何目标前检查两个文件。
    for path in targets:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"拒绝覆盖已有路径: {path}")
    payloads = [''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
                for rows in (sft_samples, dpo_samples)]
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with ExitStack() as stack:
            handles = []
            # 独占创建避免检查后的覆盖竞争；先取得两个文件，再写入。
            for path in targets:
                handles.append(stack.enter_context(path.open('x', encoding='utf-8', newline='\n')))
                created.append(path)
            for handle, payload in zip(handles, payloads):
                handle.write(payload)
    except Exception:
        # 只移除本次创建的目标，保留任何预先存在的文件。
        for path in created:
            path.unlink()
        raise
    return targets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='显式指定导出目录；目标文件不得已存在')
    args = parser.parse_args(argv)
    print('教学示例：制度、金额和产品设定均为虚构；仅展示 JSONL 数据结构。')
    print('SFT 使用示范回答；DPO 使用同一 prompt 的成对偏好；经典 RLHF 可训练奖励模型再优化策略。')
    print('是否需要 SFT、DPO 或 RLHF 取决于任务、数据、评测和预算，成本也取决于具体实现。')
    if args.output_dir is None:
        print('仅预览，不写文件。需要导出时请显式传入 --output-dir 新目录。')
        for name, rows in (('train_sft.jsonl', sft_samples), ('train_dpo.jsonl', dpo_samples)):
            print(name)
            for row in rows:
                print(json.dumps(row, ensure_ascii=False))
    else:
        try:
            paths = export_samples(args.output_dir)
        except OSError as exc:
            parser.exit(1, f'导出失败: {exc}\n')
        for path in paths:
            print(f'已导出: {path}')


if __name__ == '__main__':
    main()
