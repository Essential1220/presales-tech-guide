"""第五篇最终契约：无自测、接口边界与离线失败路径；不修改旧测试。"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import re
import unittest

import test_part5 as legacy

ROOT = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('.', '_'), ROOT / 'code' / '5' / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FinalDocumentTests(unittest.TestCase):
    def test_encoding_anchors_no_self_quiz_and_images(self):
        identifiers = []
        for name, original in legacy.ORIGINAL_ANCHORS.items():
            path = ROOT / 'md' / '5' / name
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b'\xef\xbb\xbf'))
            text = raw.decode('utf-8')
            self.assertNotIn('\ufffd', text)
            self.assertEqual(text.splitlines()[0], legacy.FIRST_LINES[name])
            self.assertTrue(text.rstrip().endswith('---'))
            self.assertEqual(text.count('### 本节回顾'), 1)
            for term in ['读完可以试着回答', '合上书答两问', '自测与追问', '学完本章自检', '①', '②']:
                self.assertNotIn(term, text)
            ids = re.findall(r'\{#([^}\s]+)\}', text)
            self.assertTrue(set(original) <= set(ids))
            identifiers.extend(ids)
            # 此轮开始时六节没有图片引用；今后新增图片仍检查本地路径。
            for image in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', text):
                if not image.startswith(('http://', 'https://', 'data:')):
                    self.assertTrue((path.parent / image).exists())
        self.assertEqual(len(identifiers), 55)
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_remaining_legacy_document_contracts(self):
        names = unittest.defaultTestLoader.getTestCaseNames(legacy.DocumentContractTests)
        for name in names:
            if name == 'test_recap_two_questions_encoding_and_forbidden_terms':
                continue  # 与本次明确禁止正文自测的要求冲突，由上面的新契约取代。
            with self.subTest(contract=name):
                getattr(legacy.DocumentContractTests(name), name)()
        for path in (ROOT / 'md' / '5').glob('*.md'):
            text = path.read_text(encoding='utf-8')
            for term in legacy.FORBIDDEN:
                self.assertNotIn(term, text)

    def test_document_json_blocks(self):
        for path in (ROOT / 'md' / '5').glob('*.md'):
            for block in re.findall(r'```json\n(.*?)\n```', path.read_text(encoding='utf-8'), re.S):
                json.loads(block)

    def test_specific_api_contract_and_sampling_limits(self):
        role = (ROOT / 'md' / '5' / '5.2.md').read_text(encoding='utf-8')
        self.assertIn('Chat Completions', role)
        self.assertIn('previous_response_id', role)
        self.assertIn('"role": "developer"', role)
        sampling = (ROOT / 'md' / '5' / '5.3.md').read_text(encoding='utf-8')
        self.assertIn('单 token', sampling)
        self.assertIn('nat', sampling)
        self.assertIn('不支持', sampling)


class RuleAndVoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoding = load('5.3_decoding_prompts.py')
        cls.techniques = load('5.4_prompt_techniques.py')
        cls.schema = load('5.5_schema_validation.py')

    def test_nonfinite_amounts_and_nonboolean_material_flags(self):
        for module, function in ((self.decoding, 'check_application'), (self.techniques, 'check_materials')):
            for amount in (float('nan'), float('inf'), -1, True):
                with self.subTest(function=function, amount=amount), self.assertRaises(ValueError):
                    getattr(module, function)(amount, True, False)
            for flags in ((1, False), (True, '未提供'), (None, False)):
                with self.assertRaises(ValueError):
                    getattr(module, function)(180, *flags)

    def test_probability_validation_shared_by_topk_and_entropy(self):
        for probabilities in ([0, 0], [-0.1, 1.1], [float('nan'), 1], [[0.5, 0.5]], [0.2, 0.2]):
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    self.decoding.top_k_distribution(probabilities, 1)
                with self.assertRaises(ValueError):
                    self.decoding.entropy(probabilities)

    def test_tie_is_not_arbitrary_winner(self):
        vote = self.techniques.majority_vote(['待补充', '材料齐备'])
        self.assertTrue(vote['tied'])
        self.assertIsNone(vote['winner'])
        self.assertFalse(vote['strict_majority'])
        # 相对多数不等于严格过半。
        vote = self.techniques.majority_vote(['A', 'A', 'B', 'C', 'D'])
        self.assertEqual(vote['winner'], 'A')
        self.assertFalse(vote['strict_majority'])

    def test_high_amount_basis_is_r2_even_with_complete_materials(self):
        for itinerary in (True, False):
            result = self.schema.make_result(260, itinerary)
            self.assertEqual(result['basis'], ['R2'])
            self.assertEqual(result['status'], '需人工复核')

    def test_unknown_amount_does_not_invent_missing_itinerary(self):
        result = self.schema.make_result(None, True)
        self.assertEqual(result['missing_items'], [])
        self.assertNotIn('行程记录', result['next_action'])

    def test_substring_does_not_validate_contradictory_action(self):
        result = self.schema.make_result()
        result['next_action'] = '先登记，再声明本次不执行登记'
        self.assertFalse(self.schema.validate_schema(result, self.schema.SCHEMA))
        self.assertTrue(self.schema.semantic_errors(result, {'amount': 180, 'has_itinerary': False}))


class LoopFailureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load('5.6_react_tool_loop.py')

    def test_normal_and_budgeted(self):
        result = self.m.run_loop()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual((result['model_rounds'], result['tool_calls'], result['executed_tools']), (3, 2, 2))
        self.assertEqual(result['validation_errors'], [])
        self.assertEqual(self.m.run_loop(max_rounds=2)['status'], 'max_rounds_reached')

    def test_unauthorized_and_missing_principal_stop_without_retry(self):
        for principal in ({'user_id': 'other'}, {}):
            result = self.m.run_loop(principal=principal)
            self.assertEqual(result['status'], 'tool_failed')
            self.assertEqual(result['model_rounds'], 2)
            self.assertEqual(result['executed_tools'], 1)
            self.assertIsNone(result['final_answer'])

    def test_forged_or_premature_final_never_completes(self):
        def premature(round_number, observations):
            return {'type': 'final', 'answer': {'registered': True}}
        result = self.m.run_loop(decision_fn=premature)
        self.assertEqual(result['status'], 'validation_failed')
        self.assertTrue(result['validation_errors'])
        self.assertIsNone(result['final_answer'])

    def test_wrong_final_after_real_observations_is_rejected(self):
        def corrupt(round_number, observations):
            decision = self.m.scripted_decision(round_number, observations)
            if decision['type'] == 'final':
                decision['answer']['status'] = '材料齐备'
            return decision
        result = self.m.run_loop(decision_fn=corrupt)
        self.assertEqual(result['executed_tools'], 2)
        self.assertEqual(result['status'], 'validation_failed')

    def test_untrusted_decider_cannot_rewrite_host_observations(self):
        def mutating(round_number, observations):
            decision = self.m.scripted_decision(round_number, observations)
            for observation in observations:
                if observation.get('tool') == 'get_application':
                    observation['result']['amount'] = 1
            return decision
        result = self.m.run_loop(decision_fn=mutating)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['final_answer']['amount'], 180)

    def test_malformed_decisions_stop(self):
        for value in (None, [], {}, {'type': 'unknown'}, {'type': 'tool_call', 'call_id': ''}):
            with self.subTest(value=value):
                result = self.m.run_loop(decision_fn=lambda *_: deepcopy(value))
                self.assertEqual(result['status'], 'invalid_decision')
                self.assertEqual(result['executed_tools'], 0)

    def test_duplicate_call_id_stops_before_second_execution(self):
        def repeat(round_number, observations):
            decision = self.m.scripted_decision(round_number, observations)
            decision['call_id'] = 'same'
            return decision
        result = self.m.run_loop(decision_fn=repeat)
        self.assertEqual(result['status'], 'invalid_decision')
        self.assertEqual(result['executed_tools'], 1)

    def test_unknown_tool_and_extra_identity_cannot_execute(self):
        host = self.m.ToolHost()
        for name, arguments in [('register_ticket', {}), ('get_application', {'application_id': 'APP-018', 'user_id': 'lin'})]:
            observed = host.execute({'call_id': 'x', 'name': name, 'arguments': arguments}, {'user_id': 'other'})
            self.assertFalse(observed['executed'])
        self.assertEqual(host.execution_log, [])


# 保留旧套件中不冲突的全部验证，不覆盖也不 monkey-patch 旧自测契约。
for _name in ('DecodingTests', 'PromptTechniqueTests', 'SchemaValidationTests', 'ToolLoopTests', 'ScriptOutputTests'):
    globals()[_name] = getattr(legacy, _name)

if __name__ == '__main__':
    unittest.main(verbosity=2)
