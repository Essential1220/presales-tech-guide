"""第四篇最终回归：数值口径、边界、脚本执行与正文结构；不访问网络。"""
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
CODE = SOURCE / "code" / "4"
MD = SOURCE / "md" / "4"


def load(filename):
    name = "part4_final_" + filename.replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, CODE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")


def document_problems(documents):
    """本篇的严格拒收规则；只检查传入文本，不改共享 checker 或基线。"""
    problems = []
    if set(documents) != set(range(1, 17)):
        problems.append("缺节或多节：必须完整覆盖 4.1—4.16")
    identifiers = set()
    forbidden = ("面试真题", "p-exam", "售前最值钱", "客户追问", "自测与追问",
                 "学完本章自检", "读完可以试着回答", "合上书答两问")
    worklogs = ("本地未找到", "本地课程资料目录", "三个外部工作目录", "三个工作资料目录",
                "backups/md/", "售前技术宝典", "本书已实际运行", "本次实际运行环境",
                "本轮编辑", "上一个 agent", "先在旧实现上得到 RED")
    for number, text in documents.items():
        first = text.splitlines()[0] if text else ""
        if not first.startswith(f"## 4.{number} ") or not re.search(r"\{#[^}]+\}\s*$", first):
            problems.append(f"4.{number}: 首行标题或锚点错误")
        if "\ufeff" in text:
            problems.append(f"4.{number}: BOM")
        if "\ufffd" in text:
            problems.append(f"4.{number}: 乱码替换字符")
        if not text.rstrip().endswith("---"):
            problems.append(f"4.{number}: 缺末尾分隔线")
        if any(phrase in text for phrase in forbidden) or re.search(
                r"(?m)^#{2,6}\s+[^\n]*(?:自测|自检|练习题|问答)", text):
            problems.append(f"4.{number}: 自测或话术")
        notes = [line for line in text.splitlines() if line.startswith((">", "**资料", "**来源"))]
        if any(phrase in line for line in notes for phrase in worklogs) or any(
                re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[/\\]", line) for line in notes):
            problems.append(f"4.{number}: 来源工作记录或本机路径")
        for left, right in ID_RE.findall(text):
            identifier = left or right
            if identifier in identifiers:
                problems.append(f"4.{number}: 重复ID {identifier}")
            identifiers.add(identifier)
    return problems


def read_documents():
    return {int(path.stem.split(".")[1]): path.read_text(encoding="utf-8")
            for path in MD.glob("4.*.md")}


class DocumentRejectionTests(unittest.TestCase):
    def test_current_manuscript(self):
        self.assertEqual(document_problems(read_documents()), [])

    def test_missing_middle_or_last_section(self):
        for missing in (8, 16):
            documents = read_documents()
            del documents[missing]
            self.assertTrue(any("缺节" in problem for problem in document_problems(documents)))

    def test_duplicate_id_and_bom_are_rejected(self):
        for suffix, reason in (("\n<span id='recap-41'></span>\n---", "重复ID"),
                               ("\ufeff", "BOM")):
            documents = read_documents()
            documents[2] += suffix
            self.assertTrue(any(reason in problem for problem in document_problems(documents)))

    def test_self_questions_are_rejected(self):
        for heading in ("### 自测", "### 自检", "### 练习题", "### 问答"):
            documents = read_documents()
            documents[1] = documents[1].rstrip()[:-3] + heading + "\n题目\n\n---\n"
            self.assertTrue(any("自测" in problem for problem in document_problems(documents)))

    def test_source_worklogs_and_machine_paths_are_rejected(self):
        for note in ("本地未找到课程", "三个外部工作目录", "backups/md/",
                     "原稿称参考《售前技术宝典》", "本轮编辑记录", "D:/课程/notes.pdf"):
            documents = read_documents()
            documents[1] = documents[1].replace("\n\n", f"\n\n> **来源**：{note}\n\n", 1)
            self.assertTrue(any("来源工作记录" in problem for problem in document_problems(documents)))


class ExecutionTests(unittest.TestCase):
    def test_all_nine_chapter_scripts(self):
        scripts = sorted(CODE.glob("*.py"))
        self.assertEqual(len(scripts), 9)
        for script in scripts:
            with self.subTest(script=script.name):
                result = subprocess.run(
                    [sys.executable, "-B", str(script)], cwd=SOURCE.parent,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    capture_output=True, text=True, encoding="utf-8", timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.strip())

    def test_core_mechanism_diagrams_use_official_assets(self):
        expected = {'3/3.9.md': 'cnn-window', '4/4.3.md': 'sampling-nucleus',
                    '6/6.6.md': 'graph-rag-path', '7/7.3.md': 'training-routes',
                    '9/9.2.md': 'packing-boundaries', '9/9.4.md': 'parallel-layout',
                    '10/10.3.md': 'grpo-group', '11/11.3.md': 'mcp-sequence',
                    '11/11.7.md': 'checkpoint-idempotency'}
        for relative, name in expected.items():
            with self.subTest(lesson=relative):
                text = (SOURCE / 'md' / relative).read_text(encoding='utf-8')
                images = re.findall(r'<img\b[^>]*>', text)
                selected = [dict(re.findall(r'([\w-]+)="([^"]*)"', image))
                            for image in images if f'data-diagram="{name}"' in image]
                self.assertEqual(len(selected), 1)
                image = selected[0]
                self.assertTrue(image.get('alt'))
                self.assertTrue(image.get('data-official'))
                asset = SOURCE / image['src']
                self.assertTrue(asset.read_bytes().startswith((b'\x89PNG\r\n\x1a\n', b'GIF8')))
                self.assertEqual(asset.read_bytes(), (SOURCE.parent / image['src']).read_bytes())
                self.assertNotRegex(text, r'<svg\b[^>]*data-diagram=')

    def test_frontier_diagrams_use_local_official_images(self):
        from html.parser import HTMLParser

        class Images(HTMLParser):
            def __init__(self):
                super().__init__()
                self.images = {}

            def handle_starttag(self, tag, attrs):
                data = dict(attrs)
                if tag == 'img' and data.get('data-official'):
                    self.images[data['data-diagram']] = data

        expected = {'4/4.5.md': {'glm-loop', 'qwen-hybrid'},
                    '11/11.4.md': {'async-harness'}}
        for relative, names in expected.items():
            parser = Images()
            parser.feed((SOURCE / 'md' / relative).read_text(encoding='utf-8'))
            self.assertEqual(set(parser.images), names)
            for image in parser.images.values():
                self.assertTrue(image.get('alt'))
                self.assertTrue(image['src'].startswith('images/'))
                asset = SOURCE / image['src']
                self.assertTrue(asset.read_bytes().startswith((b'\x89PNG\r\n\x1a\n', b'GIF8')))
                self.assertEqual(asset.read_bytes(), (SOURCE.parent / image['src']).read_bytes())

    def test_shared_loop_teaching_values(self):
        from fractions import Fraction

        def transform(h):
            return 2 * h

        def gated(h, gate):
            return h + gate * (transform(h) - h)

        self.assertEqual(transform(transform(1)), 4)
        self.assertEqual([transform(1), transform(1)], [2, 2])
        first = gated(Fraction(1), Fraction(1, 4))
        self.assertEqual(first, Fraction(5, 4))
        self.assertEqual(gated(first, 1), Fraction(5, 2))

    def test_gated_delta_teaching_values_match_expanded_rule(self):
        from fractions import Fraction

        state, key, value, beta = [Fraction(2), Fraction(5)], [1, 0], 3, Fraction(1, 2)
        for alpha, expected in ((Fraction(1), [Fraction(5, 2), 5]),
                                (Fraction(1, 2), [2, Fraction(5, 2)])):
            with self.subTest(alpha=alpha):
                decayed = [alpha * x for x in state]
                predicted = sum(x * k for x, k in zip(decayed, key))
                result = [x + beta * (value - predicted) * k for x, k in zip(decayed, key)]
                expanded = [alpha * (x - beta * sum(s * k for s, k in zip(state, key)) * k)
                            + beta * value * k for x, k in zip(state, key)]
                self.assertEqual(result, expected)
                self.assertEqual(result, expanded)

    def test_structure_and_preserved_figures(self):
        ids = []
        self.assertEqual(len(list(MD.glob("4.*.md"))), 16)
        for number in range(1, 17):
            text = (MD / f"4.{number}.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith(f"## 4.{number} "))
            self.assertTrue(text.rstrip().endswith("---"))
            self.assertNotIn("\ufeff", text)
            self.assertNotIn("\ufffd", text)
            for phrase in ("本次实际运行环境", "本书已实际运行", "先在旧实现上得到 RED", "自测与追问"):
                self.assertNotIn(phrase, text)
            ids.extend(re.findall(r"\{#([^}]+)\}|\bid=[\"']([^\"']+)", text))
        flat = [left or right for left, right in ids]
        self.assertEqual(len(flat), len(set(flat)))
        additions = {'d44-chunked-prefill', 'd45-loop-transformer', 'd49-base-instruct',
                     'd412-grpo-group-rewards', 'd412-thinking-products',
                     'd45-qwen4-202611', 'd412-claude-202611'}
        self.assertTrue(additions.issubset(flat))
        original = set(flat) - additions
        self.assertEqual(len(original), 145)
        self.assertEqual(hashlib.sha256("\n".join(sorted(original)).encode("utf-8")).hexdigest(),
                         "d1ee4d41fcac8b9d46b1f01cf5df7dafa6089cc8b137b67fc6497dc77ebf32b1")
        figure_hashes = {
            2: "dd8a96c8150cca79e845531dae3c1fa0d2c124bf0dc4254b64ba94df3aca950c",
            4: "b84c97e77fdde73fb9ad464d1047ca951f05cd61fcf8552f93576642fc578849",
            5: "6d9e29039a3c555bed5018836f4e998829359c8ec55eb7d0217a31febd2ce793",
        }
        for number, expected in figure_hashes.items():
            text = (MD / f"4.{number}.md").read_text(encoding="utf-8")
            figures = re.findall(r"<svg\b[\s\S]*?</svg>", text)
            original = [figure for figure in figures if 'data-diagram=' not in figure]
            self.assertEqual(len(original), 1)
            self.assertEqual(len(figures), 1)
            self.assertEqual(hashlib.sha256(original[0].encode("utf-8")).hexdigest(), expected)


class GenerationAndResourceTests(unittest.TestCase):
    def test_sequence_greedy_is_not_joint_optimum(self):
        self.assertGreater(0.6, 0.4)
        self.assertLess(0.6 * 0.51, 0.4 * 0.99)

    def test_online_softmax_two_blocks(self):
        scores, values = [0.0, math.log(3), math.log(2)], [2.0, 4.0, 8.0]
        maximum, denominator, numerator = -math.inf, 0.0, 0.0
        for start, end in ((0, 2), (2, 3)):
            new_max = max(maximum, max(scores[start:end]))
            rescale = math.exp(maximum - new_max)
            denominator = denominator * rescale + sum(math.exp(x - new_max) for x in scores[start:end])
            numerator = numerator * rescale + sum(math.exp(scores[i] - new_max) * values[i] for i in range(start, end))
            maximum = new_max
        self.assertAlmostEqual(numerator / denominator, 5.0)

    def test_moe_selected_weights(self):
        gates = [math.exp(2) / (math.exp(2) + math.exp(1)), math.exp(1) / (math.exp(2) + math.exp(1))]
        output = [gates[0] * 2 + gates[1] * 0, gates[0] * 0 + gates[1] * 4]
        self.assertAlmostEqual(sum(gates), 1)
        self.assertAlmostEqual(output[0], 1.462117157)
        self.assertAlmostEqual(output[1], 1.075765685)

    def test_kv_and_page_accounting(self):
        per_token = 2 * 32 * 8 * 128 * 2
        self.assertEqual(per_token, 128 * 1024)
        self.assertEqual(per_token * 32768, 4 * 2**30)
        self.assertEqual(math.ceil(17 / 16), 2)
        self.assertEqual((3 + 2 + 2) * 16 - (40 + 17 + 17), 38)
        self.assertEqual((7 - 2) * 16 * per_token, 10 * 2**20)

    def test_latency_counts_output_intervals(self):
        module = load("4.15_cost_calculator.py")
        ttft, decode, tpot = module.latency_example(1200, 300, 50000, 100)
        self.assertAlmostEqual(ttft, 0.024)
        self.assertAlmostEqual(decode, 2.99)
        self.assertAlmostEqual(ttft + decode, 3.014)
        self.assertEqual(module.latency_example(1200, 1, 50000, 100)[1], 0)
        self.assertAlmostEqual(tpot, 0.01)

    def test_monthly_cache_costs_unchanged(self):
        module = load("4.15_cost_calculator.py")
        for hit, expected in ((0, 144), (0.2, 132.48), (0.5, 115.2), (0.8, 97.92), (1, 86.4)):
            self.assertAlmostEqual(module.monthly_cost(1000, 30, 1200, 300, module.HYPOTHETICAL_PRICE, hit), expected)


class IndependentCalculationTests(unittest.TestCase):
    """直接从定义复算，不引用教学脚本的计算结果作为期望值。"""
    def test_scaling_loss_floor_and_sequence_loss(self):
        base = 3.2 * (10**20)**-0.05
        extra = 3.2 * (10**20 * 2**20)**-0.05
        self.assertAlmostEqual(base, 0.32)
        self.assertAlmostEqual(extra, 0.16)
        self.assertAlmostEqual(0.12 + extra, 0.28)
        self.assertNotAlmostEqual(0.12 + extra, (0.12 + base) / 2)
        loss = -(math.log(0.5) + math.log(0.25)) / 2
        self.assertAlmostEqual(loss, 1.0397207708)
        self.assertAlmostEqual(math.exp(loss), math.sqrt(8))

    def test_embedding_output_projection(self):
        table = [[1, 0], [0, 1], [1, 1], [-1, 0]]
        self.assertEqual([table[i] for i in [2, 0]], [[1, 1], [1, 0]])
        logits = [sum(x * y for x, y in zip([1, 2], row)) for row in table]
        self.assertEqual(logits, [1, 2, 3, -1])
        denominator = sum(math.exp(value - max(logits)) for value in logits)
        probabilities = [math.exp(value - max(logits)) / denominator for value in logits]
        self.assertAlmostEqual(probabilities[2], 0.6572330228)
        self.assertAlmostEqual(sum(probabilities), 1)

    def test_toy_output_projection_and_temperature(self):
        output_matrix = [[0.1, 1.0, 0.4, 0.3, 0], [0.2, 0.3, 1.0, 0.4, 0]]
        self_weight = math.exp(0.48) / (1 + math.exp(0.48))
        logits = [(1 - self_weight) * output_matrix[0][j]
                  + self_weight * output_matrix[1][j] for j in range(5)]
        expected_logits = [0.162, 0.568, 0.771, 0.362, 0]
        for actual, expected in zip(logits, expected_logits):
            self.assertAlmostEqual(actual, expected, delta=0.0005)
        probabilities = [math.exp(z) / sum(math.exp(x) for x in logits) for z in logits]
        for actual, expected in zip(probabilities, [0.156, 0.234, 0.287, 0.191, 0.133]):
            self.assertAlmostEqual(actual, expected, delta=0.0005)
        candidates = [3, 2.2, 2, 1.8, 1]
        for temperature, entropy in ((0.1, 0.004), (0.5, 0.981), (1, 1.416), (2, 1.558), (5, 1.601)):
            weights = [math.exp((z - max(candidates)) / temperature) for z in candidates]
            p = [weight / sum(weights) for weight in weights]
            self.assertAlmostEqual(-sum(x * math.log(x) for x in p), entropy, delta=0.0005)
            self.assertEqual(max(range(len(p)), key=p.__getitem__), 0)

    def test_cross_attention_scaling(self):
        vectors = [[1, 0], [0, 1], [1, 1]]
        for query, expected in (([1, 0], [0.802224185, 0.598887908]),
                                ([0, 1], [0.598887908, 0.802224185])):
            scores = [sum(a * b for a, b in zip(query, vector)) / math.sqrt(2)
                      for vector in vectors]
            weights = [math.exp(score) / sum(math.exp(x) for x in scores) for score in scores]
            output = [sum(weight * vector[j] for weight, vector in zip(weights, vectors))
                      for j in range(2)]
            for actual, target in zip(output, expected):
                self.assertAlmostEqual(actual, target, places=7)

    def test_online_softmax_rescales_both_accumulators(self):
        for scores, values in (([0, math.log(3), math.log(2)], [2, 4, 8]),
                               ([math.log(2), 0, math.log(3)], [8, 2, 4]),
                               ([1000, 1001, 999], [2, -1, 5])):
            peak = max(scores)
            weights = [math.exp(score - peak) for score in scores]
            expected = sum(w * v for w, v in zip(weights, values)) / sum(weights)
            for block_size in (1, 2, 3):
                maximum, denominator, numerator = -math.inf, 0.0, 0.0
                for start in range(0, len(scores), block_size):
                    end = min(len(scores), start + block_size)
                    new_max = max(maximum, max(scores[start:end]))
                    factor = math.exp(maximum - new_max)
                    denominator = factor * denominator + sum(math.exp(x - new_max) for x in scores[start:end])
                    numerator = factor * numerator + sum(math.exp(scores[j] - new_max) * values[j]
                                                          for j in range(start, end))
                    maximum = new_max
                self.assertAlmostEqual(numerator / denominator, expected)

    def test_page_translation_tail_waste_and_sharing(self):
        block_table, block_size, position = [7, 2, 11], 16, 33
        logical, offset = divmod(position, block_size)
        self.assertEqual((block_table[logical], offset), (11, 1))
        lengths = [40, 17, 17]
        slots = sum(math.ceil(length / block_size) * block_size for length in lengths)
        self.assertEqual(slots, 112)
        self.assertEqual(slots - sum(lengths), 38)
        self.assertEqual(slots * 131072 / 2**20, 14)
        self.assertEqual(sum(lengths) * 131072 / 2**20, 9.25)
        # 32 个相同前缀位置只存两块，两个分支尾块各一块。
        self.assertEqual((6 - 4) * block_size * 131072 / 2**20, 4)

    def test_moe_assignment_capacity(self):
        assignments = [8, 4, 2, 2]
        self.assertEqual(sum(assignments), 8 * 2)
        capacity = math.ceil(1.25 * (8 * 2) / 4)
        self.assertEqual(capacity, 5)
        self.assertEqual(sum(max(0, count - capacity) for count in assignments), 3)

    def test_break_even_and_paired_evaluation(self):
        self.assertAlmostEqual(30000 / (0.05 - 0.01), 750000)
        self.assertAlmostEqual(30000 / (0.02 - 0.01), 3000000)
        self.assertEqual(30000 + 0.01 * 100000, 31000)
        self.assertEqual(0.05 * 1000000, 50000)
        self.assertAlmostEqual(math.sqrt(0.9 * 0.1 / 40), 0.0474341649)
        # 配对表 [同时对, 仅A对, 仅B对, 同时错]，不是两次独立比例检验。
        both, a_only, b_only, neither = 32, 2, 4, 2
        self.assertEqual((both + a_only, both + b_only, both + a_only + b_only + neither), (34, 36, 40))
        self.assertEqual(2 * sum(math.comb(6, k) for k in range(3)) / 2**6, 0.6875)

    def test_compute_optimal_teaching_loss(self):
        loss = lambda n, d: 1 + 1 / math.sqrt(n) + 1 / math.sqrt(d)
        self.assertEqual([loss(n, 16 / n) for n in (1, 4, 16)], [2.25, 2, 2.25])
        self.assertAlmostEqual(loss(8, 8), 1.7071067812)
        self.assertGreater(loss(2, 8), loss(4, 4))

    def test_verifier_coverage_and_false_acceptance(self):
        self.assertAlmostEqual(1 - 0.4**5, 0.98976)
        self.assertAlmostEqual(0.8 * (1 - 0.4**5), 0.791808)
        self.assertAlmostEqual(1 - 0.95**20, 0.6415140776)
        self.assertEqual(5 * 2000 + 5 * 300, 11500)

    def test_rope_relative_position_and_interpolation(self):
        def rotate(vector, position, theta):
            a, b = vector
            c, s = math.cos(position * theta), math.sin(position * theta)
            return [a * c - b * s, a * s + b * c]
        theta = math.pi / 6
        for m, n, expected in ((2, 5, 0), (3, 6, 0), (2, 4, 0.5)):
            q, k = rotate([1, 0], m, theta), rotate([1, 0], n, theta)
            dot = sum(a * b for a, b in zip(q, k))
            self.assertAlmostEqual(dot, expected)
            self.assertAlmostEqual(dot, math.cos((n - m) * theta))
        self.assertEqual(12000 / 4, 3000)
        self.assertEqual(16383 / 4, 4095.75)
        self.assertLess(16383 / 4, 4096)

    def test_integrated_execution_chain(self):
        cached_positions = 1000 + (100 - 1)
        payload = cached_positions * 2 * 32 * 8 * 128 * 2
        self.assertEqual(payload, 144048128)
        self.assertEqual(payload / 2**20, 137.375)
        self.assertAlmostEqual((1000 * 2 + 100 * 8) / 1e6, 0.0028)
        self.assertAlmostEqual((200 * 2 + 800 * 0.4 + 100 * 8) / 1e6, 0.00152)


class DataAndQualityTests(unittest.TestCase):
    def test_grounding_denominators_and_no_citations(self):
        module = load("4.6_hallucination_check.py")
        metrics = module.grounding_metrics(module.CLAIMS)
        self.assertEqual((metrics["total"], metrics["supported"], metrics["intrinsic"], metrics["extrinsic"]), (5, 2, 2, 1))
        self.assertEqual(float(metrics["citation_precision"]), 0.25)
        uncited = [{**claim, "cited": False} for claim in module.CLAIMS]
        self.assertIsNone(module.grounding_metrics(uncited)["citation_precision"])
        self.assertAlmostEqual(module.strict_majority_probability(5, 0.6), 0.68256)

    def test_repetition_empty_denominator_and_sampling(self):
        module = load("4.7_repetition_metrics.py")
        self.assertAlmostEqual(module.repetition_rate(module.SHORT_TEXT, 2), 1 / 3)
        self.assertEqual(module.repetition_rate([], 2), 0)
        self.assertEqual(module.repetition_rate(["甲"], 2), 0)
        probabilities = module.softmax([3, 2.2, 2, 1.8, 1])
        self.assertEqual(module.top_p_indices(probabilities, 0.8), [0, 1, 2])
        self.assertEqual(module.top_p_indices(probabilities, 0.9), [0, 1, 2, 3])
        self.assertAlmostEqual(module.sign_aware_penalty(-1.2, True), -1.44)

    def test_memory_totals(self):
        module = load("4.8_memory_window.py")
        self.assertEqual(module.run_window()[-1].retained_tokens, 820)
        self.assertEqual(module.summary_policy()["total_tokens"], 890)

    def test_selection_values_preserved(self):
        module = load("4.10_selection_matrix.py")
        for name, score in (("A", 3.85), ("B", 4.25), ("C", 3.55)):
            self.assertAlmostEqual(float(module.evaluate(name)["weighted"]), score)
        self.assertFalse(module.evaluate("C")["eligible"])

    def test_compute_and_semantic_dedup_failure(self):
        module = load("4.11_pretraining_budget.py")
        budget = module.training_budget(7 * 10**9, 140 * 10**9)
        self.assertEqual(budget, 588 * 10**19)
        self.assertAlmostEqual(module.gpu_time(budget, 1024, 100e12, 0.4) / 86400, 1.6615125868)
        with self.assertRaises(ValueError):
            module.gpu_time(budget, 1024, 100e12, 1.1)
        self.assertEqual(module.jaccard(module.shingles("合同金额为1000元"), module.shingles("合同金额为10000元")), 1)

    def test_reasoning_budget_and_total_output(self):
        module = load("4.12_reasoning_budget.py")
        self.assertAlmostEqual(module.request_cost(1200, 300, 6000, module.HYPOTHETICAL_PRICE), 0.0528)
        self.assertAlmostEqual(module.request_cost(1200, 300, 6000, module.HYPOTHETICAL_PRICE, 900), 0.05136)
        self.assertAlmostEqual(1 - (1 - 0.6)**5, 0.98976)
        self.assertAlmostEqual(0.98976 * 0.8, 0.791808)

    def test_long_context_tie_favors_later_position(self):
        module = load("4.13_long_context_toy.py")
        fact = module.FACTS[0]
        correct = "".join(fact)
        wrong = fact[0] + fact[1] + "错误值"
        self.assertTrue(module.retrieve([wrong, correct], fact, 1))
        self.assertFalse(module.retrieve([correct, wrong], fact, 1))
        self.assertEqual(module.evaluate("beginning", True), (1 / 3, 0))
        self.assertEqual(module.evaluate("middle", True), (122 / 150, 0.5))
        self.assertEqual(module.evaluate("end", True), (1, 1))

    def test_quantization_metadata_and_byte_rounding(self):
        module = load("4.14_quantization_demo.py")
        self.assertEqual(module.grouped_int4_memory()[2:4], (109375000, 3609375000))
        self.assertEqual(module.grouped_int4_memory(metadata_bytes=3)[2:4], (164062500, 3664062500))
        self.assertEqual(module.grouped_int4_memory(3, 128)[0], 2)
        rows = {name: payload for name, payload, _, _ in module.weight_memory_rows(3)}
        self.assertEqual(rows["INT4（理想打包）"], 2)

    def test_quantization_legal_codes_and_half_step(self):
        module = load("4.14_quantization_demo.py")
        for values in ([0, 0], [0.2, 0.6, 1.0], [-3, -2], [-3.5, 0, 11.5]):
            codes, scale, zero, decoded = module.asymmetric_quantize(values, 4)
            self.assertTrue(all(0 <= code <= 15 for code in codes))
            self.assertTrue(0 <= zero <= 15)
            self.assertTrue(scale > 0)
            self.assertEqual(len(decoded), len(values))
        self.assertAlmostEqual(abs((round(0.26 / 0.1) + 2 - 2) * 0.1 - 0.26), 0.04)


if __name__ == "__main__":
    unittest.main(verbosity=2)
