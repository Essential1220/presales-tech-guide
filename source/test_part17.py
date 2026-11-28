"""第17篇离线回归：不使用真实账号、网络、磁盘数据库或第三方 Python 包。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
import hashlib
import hmac
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "part17_lab", SOURCE / "code" / "17" / "integration_lab.py")
lab = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lab
SPEC.loader.exec_module(lab)


def employee(**changes):
    p = lab.Principal("A", "U-17", frozenset({"employee"}),
                      frozenset({"P-17"}), True, 7)
    return replace(p, **changes)


def order(**changes):
    r = lab.Resource("A", "O-17", "U-17", frozenset({"P-17"}), 7)
    return replace(r, **changes)


class AuthorizationTests(unittest.TestCase):
    def test_role_and_resource_scope_are_both_required(self):
        self.assertTrue(lab.permit(employee(), order(), "read"))
        self.assertFalse(lab.permit(employee(roles=frozenset()), order(), "read"))
        self.assertFalse(lab.permit(employee(), order(owner="U-18", groups=frozenset()), "read"))

    def test_group_read_does_not_grant_export(self):
        self.assertTrue(lab.permit(employee(subject="U-18"), order(), "read"))
        self.assertFalse(lab.permit(employee(), order(), "export"))
        self.assertTrue(lab.permit(employee(roles=frozenset({"manager"})), order(), "export"))

    def test_tenant_is_checked_even_for_manager_or_same_owner(self):
        self.assertFalse(lab.permit(employee(tenant="B", roles=frozenset({"manager"})), order(), "read"))

    def test_context_excludes_unauthorized_high_scores_and_irrelevant_content(self):
        allowed = order(object_id="D-1")
        hidden = order(object_id="D-2", owner="U-other", groups=frozenset())
        candidates = [(hidden, 99, "不可进入模型"), (allowed, 2, "交付说明")]
        self.assertEqual(lab.select_context(employee(), candidates, top_k=1), [("D-1", "交付说明")])
        self.assertEqual(lab.select_context(employee(), [(allowed, 0, "不相关")]), [])
        self.assertEqual(lab.select_context(employee(version=8), candidates), [])

    def test_unknown_action_inactive_and_stale_policy_fail_closed(self):
        self.assertFalse(lab.permit(employee(), order(), "delete"))
        self.assertFalse(lab.permit(employee(active=False), order(), "read"))
        self.assertFalse(lab.permit(employee(), order(policy_version=8), "read"))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.store = lab.TicketStore()
        self.addCleanup(self.store.close)
        self.body = {"order_id": "O-17", "title": "查询交付"}

    def test_lost_response_retry_returns_one_ticket_one_outbox(self):
        first = self.store.submit(employee(), order(), "K-17", self.body)
        retry = self.store.submit(employee(), order(), "K-17", dict(reversed(list(self.body.items()))))
        self.assertEqual((first, retry), ("T-01", "T-01"))
        self.assertEqual(self.store.counts(), (1, 1, 1))

    def test_same_key_changed_payload_conflicts(self):
        self.store.submit(employee(), order(), "K-17", self.body)
        with self.assertRaises(lab.Conflict):
            self.store.submit(employee(), order(), "K-17", self.body | {"title": "另一件事"})
        self.assertEqual(self.store.counts(), (1, 1, 1))

    def test_authorize_before_returning_cached_result(self):
        self.store.submit(employee(), order(), "K-17", self.body)
        with self.assertRaises(PermissionError):
            self.store.submit(employee(active=False), order(), "K-17", self.body)

    def test_idempotency_scope_includes_tenant_and_subject(self):
        self.store.submit(employee(), order(), "K-17", self.body)
        self.store.submit(employee(subject="U-18"), order(), "K-17", self.body)
        self.store.submit(employee(tenant="B"), order(tenant="B"), "K-17", self.body)
        self.assertEqual(self.store.counts(), (3, 3, 3))

    def test_concurrent_requests_do_not_duplicate_business_rows(self):
        def submit(_):
            return self.store.submit(employee(), order(), "K-17", self.body)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(submit, range(16)))
        self.assertEqual(set(results), {"T-01"})
        self.assertEqual(self.store.counts(), (1, 1, 1))

    def test_precommit_failure_rolls_back_ticket_key_and_outbox(self):
        with self.assertRaises(RuntimeError):
            self.store.submit(employee(), order(), "K-17", self.body, fail_before_commit=True)
        self.assertEqual(self.store.counts(), (0, 0, 0))
        self.assertEqual(self.store.submit(employee(), order(), "K-17", self.body), "T-01")

    def test_input_rejects_unexpected_identity_fields_and_wrong_order(self):
        for body in (self.body | {"role": "manager"}, self.body | {"order_id": "O-18"},
                     self.body | {"title": 42}, self.body | {"title": ""}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.store.submit(employee(), order(), "K-17", body)
        self.assertEqual(self.store.counts(), (0, 0, 0))

    def test_event_ack_loss_duplicate_and_out_of_order_snapshot(self):
        self.store.submit(employee(), order(), "K-17", self.body)
        event = self.store.events()[0]
        self.assertEqual(self.store.consume(event, "A"), "applied")
        self.assertEqual(self.store.consume(event, "A"), "duplicate")
        newer = event | {"event_id": "EV-03", "version": 3, "status": "CLOSED"}
        older = event | {"event_id": "EV-02", "version": 2}
        self.assertEqual(self.store.consume(newer, "A"), "applied")
        self.assertEqual(self.store.consume(older, "A"), "stale")
        self.assertEqual(self.store.projection("A", "T-01"), (3, "CLOSED"))

    def test_equal_object_version_with_different_state_is_a_conflict(self):
        self.store.submit(employee(), order(), "K-17", self.body)
        event = self.store.events()[0]
        self.store.consume(event, "A")
        with self.assertRaises(lab.Conflict):
            self.store.consume(event | {"event_id": "EV-other", "status": "CLOSED"}, "A")
        self.assertEqual(self.store.projection("A", "T-01"), (1, "OPEN"))

    def test_new_signed_message_with_same_business_key_does_not_duplicate_ticket(self):
        import secrets
        secret = secrets.token_bytes(32)
        keys = {"demo-v1": lab.KeyRecord(secret, "A", 2000)}
        guard = lab.ReplayGuard()
        for nonce, now in (("N-1", 1000), ("N-2", 1002)):
            request = lab.SignedRequest("demo-v1", "A", "POST",
                "https://localhost:9443/v1/tickets", "application/json",
                "K-17", now, nonce, json.dumps(self.body).encode("utf-8"))
            lab.verify_request(request, lab.sign_request(request, secret), keys, guard, now)
            self.assertEqual(self.store.submit(employee(), order(), "K-17", self.body), "T-01")
        self.assertEqual(self.store.counts(), (1, 1, 1))

    def test_event_collision_wrong_tenant_and_rollback(self):
        self.store.submit(employee(), order(), "K-17", self.body)
        event = self.store.events()[0]
        with self.assertRaises(PermissionError):
            self.store.consume(event, "B")
        with self.assertRaises(RuntimeError):
            self.store.consume(event, "A", fail_before_commit=True)
        self.assertIsNone(self.store.projection("A", "T-01"))
        self.assertEqual(self.store.consume(event, "A"), "applied")
        with self.assertRaises(lab.Conflict):
            self.store.consume(event | {"status": "CLOSED"}, "A")


class DeadlineTests(unittest.TestCase):
    def test_total_budget_independently_calculated_with_exact_arithmetic(self):
        # 独立手算，不调用待测函数来生成期望值。
        spent_before_last = sum(map(Fraction, [3000, 400, 3000, 800]))
        last_allowance = Fraction(8000) - spent_before_last
        self.assertEqual((spent_before_last, last_allowance), (7200, 800))
        result = lab.simulate_retry([lab.Attempt(0, 5000)] * 3,
                                    jitter_fractions=[1, 1])
        self.assertEqual((result.attempts, result.elapsed_ms, result.outcome), (3, 8000, "deadline"))
        self.assertEqual(result.allowances_ms, (3000, 3000, 800))

    def test_explicit_quota_exhaustion_does_not_enter_429_retry_loop(self):
        result = lab.simulate_retry([lab.Attempt(429, 20, error_code="quota_exhausted"),
                                    lab.Attempt(200, 10)])
        self.assertEqual((result.attempts, result.elapsed_ms, result.outcome), (1, 20, "stop"))

    def test_invalid_time_budgets_and_durations_are_rejected(self):
        for kwargs in ({"budget_ms": -1}, {"per_attempt_ms": 0}, {"max_attempts": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                lab.simulate_retry([lab.Attempt(200, 10)], **kwargs)
        with self.assertRaises(ValueError):
            lab.simulate_retry([lab.Attempt(200, -10)])

    def test_403_stops_without_sleep_or_second_attempt(self):
        for status in (400, 401, 403, 409, 422):
            with self.subTest(status=status):
                result = lab.simulate_retry([lab.Attempt(status, 20), lab.Attempt(200, 10)])
                self.assertEqual((result.attempts, result.elapsed_ms, result.outcome), (1, 20, "stop"))

    def test_retry_after_cannot_be_shortened_to_fit_budget(self):
        result = lab.simulate_retry([lab.Attempt(429, 100, 9000), lab.Attempt(200, 10)])
        self.assertEqual((result.attempts, result.elapsed_ms, result.outcome), (1, 100, "budget"))

    def test_unsafe_write_is_unknown_not_automatically_retried(self):
        result = lab.simulate_retry([lab.Attempt(0, 200), lab.Attempt(200, 10)], retry_safe=False)
        self.assertEqual((result.attempts, result.outcome), (1, "unknown"))

    def test_retry_success_and_attempt_limit(self):
        result = lab.simulate_retry([lab.Attempt(503, 50), lab.Attempt(200, 100)], jitter_fractions=[0.5])
        self.assertEqual((result.attempts, result.elapsed_ms, result.outcome), (2, 350, "success"))
        result = lab.simulate_retry([lab.Attempt(503, 10)] * 5, jitter_fractions=[0, 0])
        self.assertEqual((result.attempts, result.outcome), (3, "attempt_limit"))


class LoginAndLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.claims = {"iss": "https://localhost:9443/idp", "aud": "assistant-web",
                       "sub": "U-17", "iat": 1000, "exp": 1300, "nonce": "N-login"}
        self.tx = lab.LoginTransaction("S-login", "N-login", "browser-17", 1200)

    def test_pkce_matches_rfc7636_appendix_b_known_vector(self):
        verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        self.assertEqual(lab.pkce_s256(verifier), "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")

    def test_login_transaction_is_browser_bound_and_single_use(self):
        with self.assertRaises(PermissionError):
            self.tx.finish("other-browser", "S-login", self.claims, 1100)
        self.assertEqual(self.tx.finish("browser-17", "S-login", self.claims, 1100),
                         ("https://localhost:9443/idp", "U-17"))
        with self.assertRaises(PermissionError):
            self.tx.finish("browser-17", "S-login", self.claims, 1100)

    def test_state_and_transaction_expiry(self):
        for browser, state, now in (("browser-17", "bad-state", 1100),
                                    ("browser-17", "S-login", 1200)):
            with self.subTest(state=state, now=now), self.assertRaises(PermissionError):
                self.tx.finish(browser, state, self.claims, now)

    def test_id_claims_reject_wrong_issuer_audience_nonce_and_times(self):
        for changes in ({"iss": "https://localhost:9555/idp"}, {"aud": "other-web"},
                        {"aud": ["assistant-web", "untrusted-web"]}, {"nonce": "wrong"},
                        {"exp": 1100}, {"exp": True}, {"iat": 1200}, {"sub": ""},
                        {"azp": "other-web"}, {"nbf": 1200}):
            with self.subTest(changes=changes), self.assertRaises(PermissionError):
                lab.validate_id_claims(self.claims | changes, "N-login", 1100)

    def test_missing_required_id_claim_fails(self):
        for field in self.claims:
            claims = self.claims.copy()
            del claims[field]
            with self.subTest(field=field), self.assertRaises(PermissionError):
                lab.validate_id_claims(claims, "N-login", 1100)

    def test_resource_server_has_different_audience_and_token_type_rules(self):
        access = {"iss": "https://localhost:9443/idp", "aud": "ticket-api", "sub": "U-17",
                  "exp": 1300, "scope": "tickets:create tickets:read"}
        lab.validate_access_claims(access, "at+jwt", "tickets:create", 1100)
        for claims, kind in ((self.claims, "JWT"), (access, "JWT"),
                             (access | {"aud": "assistant-web"}, "at+jwt"),
                             (access | {"scope": "tickets:read"}, "at+jwt")):
            with self.subTest(kind=kind, claims=claims), self.assertRaises(PermissionError):
                lab.validate_access_claims(claims, kind, "tickets:create", 1100)

    def test_offboarding_rejects_old_session_and_delayed_active_snapshot(self):
        directory = lab.Directory()
        self.assertTrue(directory.apply_snapshot(employee()))
        directory.open_session("session-17", "A", "U-17")
        self.assertEqual(directory.resolve_session("session-17"), employee())
        self.assertTrue(directory.apply_snapshot(employee(active=False, version=8,
                                                          roles=frozenset(), groups=frozenset())))
        self.assertFalse(directory.apply_snapshot(employee(version=7)))
        with self.assertRaises(PermissionError):
            directory.resolve_session("session-17")
        with self.assertRaises(PermissionError):
            directory.open_session("new-session", "A", "U-17")

    def test_same_source_version_changed_content_is_not_a_duplicate(self):
        directory = lab.Directory()
        directory.apply_snapshot(employee())
        self.assertFalse(directory.apply_snapshot(employee()))
        with self.assertRaises(lab.Conflict):
            directory.apply_snapshot(employee(active=False))

    def test_group_change_invalidates_session_even_while_active(self):
        directory = lab.Directory()
        directory.apply_snapshot(employee())
        directory.open_session("session-17", "A", "U-17")
        directory.apply_snapshot(employee(version=8, groups=frozenset()))
        with self.assertRaises(PermissionError):
            directory.resolve_session("session-17")


class SignatureTests(unittest.TestCase):
    def setUp(self):
        # 每次随机生成，只在进程内存使用，不读取用户密钥。
        import secrets
        self.secret = secrets.token_bytes(32)
        self.keys = {"demo-v1": lab.KeyRecord(self.secret, "A", 2000)}
        self.guard = lab.ReplayGuard()
        self.request = lab.SignedRequest("demo-v1", "A", "POST",
            "https://localhost:9443/v1/tickets?mode=normal", "application/json",
            "K-17", 1000, "nonce-17", b'{"order_id":"O-17","title":"demo"}')

    def test_hmac_primitive_matches_rfc4231_case_1(self):
        self.assertEqual(hmac.new(bytes([0x0b]) * 20, b"Hi There", hashlib.sha256).hexdigest(),
                         "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7")

    def test_base_encoding_has_independent_expected_field_order(self):
        r = replace(self.request, body=b"abc")
        expected = ('["part17-offline-v1","demo-v1","A","POST",'
                    '"https://localhost:9443/v1/tickets?mode=normal","application/json",'
                    '"K-17",1000,"nonce-17",'
                    '"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"]').encode()
        self.assertEqual(lab.signature_base(r), expected)

    def test_valid_message_replay_rejected_but_new_nonce_keeps_business_key(self):
        signature = lab.sign_request(self.request, self.secret)
        lab.verify_request(self.request, signature, self.keys, self.guard, 1001)
        with self.assertRaises(PermissionError):
            lab.verify_request(self.request, signature, self.keys, self.guard, 1002)
        retry = replace(self.request, nonce="nonce-18", created=1002)
        lab.verify_request(retry, lab.sign_request(retry, self.secret), self.keys, self.guard, 1002)
        self.assertEqual(retry.idempotency_key, "K-17")

    def test_modification_to_each_covered_field_fails_before_nonce_consumption(self):
        signature = lab.sign_request(self.request, self.secret)
        changes = ({"body": b"{}"}, {"target": "https://localhost:9443/v1/tickets?mode=other"},
                   {"method": "DELETE"}, {"content_type": "text/plain"},
                   {"idempotency_key": "K-18"}, {"nonce": "other-nonce"},
                   {"created": 1001}, {"tenant": "B"}, {"kid": "unknown-key"})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(PermissionError):
                lab.verify_request(replace(self.request, **change), signature, self.keys, self.guard, 1001)
        lab.verify_request(self.request, signature, self.keys, self.guard, 1001)

    def test_expiry_future_time_revocation_and_wrong_key_scope(self):
        for request, keys, now in (
            (self.request, self.keys, 1300),
            (replace(self.request, created=1010), self.keys, 1000),
            (self.request, {"demo-v1": replace(self.keys["demo-v1"], active=False)}, 1001),
            (self.request, {"demo-v1": replace(self.keys["demo-v1"], tenant="B")}, 1001),
            (self.request, {"demo-v1": replace(self.keys["demo-v1"], expires=1001)}, 1001)):
            with self.subTest(now=now, request=request), self.assertRaises(PermissionError):
                lab.verify_request(request, lab.sign_request(request, self.secret), keys, self.guard, now)

    def test_future_skew_and_nonce_retention_cover_entire_valid_window(self):
        # 独立边界：创建1005、允许超前5、有效至1305（不含）。
        request = replace(self.request, created=1005)
        signature = lab.sign_request(request, self.secret)
        lab.verify_request(request, signature, self.keys, self.guard, 1000)
        with self.assertRaises(PermissionError):
            lab.verify_request(request, signature, self.keys, self.guard, 1304)
        with self.assertRaises(PermissionError):
            lab.verify_request(request, signature, self.keys, self.guard, 1305)
        too_future = replace(self.request, created=1006, nonce="new-nonce")
        with self.assertRaises(PermissionError):
            lab.verify_request(too_future, lab.sign_request(too_future, self.secret),
                               self.keys, self.guard, 1000)

    def test_replay_store_failure_does_not_bypass_validation(self):
        class UnavailableGuard:
            def consume(self, *args):
                raise RuntimeError("offline replay store unavailable")
        with self.assertRaises(RuntimeError):
            lab.verify_request(self.request, lab.sign_request(self.request, self.secret),
                               self.keys, UnavailableGuard(), 1001)

    def test_concurrent_replay_only_one_is_accepted(self):
        signature = lab.sign_request(self.request, self.secret)
        def verify(_):
            try:
                lab.verify_request(self.request, signature, self.keys, self.guard, 1001)
                return 1
            except PermissionError:
                return 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(verify, range(16))), 1)


class TextAndMessageTests(unittest.TestCase):
    def test_old_anchors_picture_utf8_and_separators(self):
        anchors = set()
        for index in range(1, 9):
            text = (SOURCE / "md" / "17" / f"17.{index}.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith(f"## 17.{index} "))
            self.assertNotIn("\ufffd", text)
            self.assertTrue(text.rstrip().endswith("---"))
            anchors.update(re.findall(r"\{#([^}\s]+)\}|\bid=[\"']([^\"']+)[\"']", text))
        # 基线33个，check_part.py另外按原值逐一核对。
        self.assertEqual(len(anchors), 33)
        text = (SOURCE / "md" / "17" / "17.4.md").read_text(encoding="utf-8")
        figure = re.search(r"<figure>[\s\S]*?</figure>", text).group()
        self.assertEqual(hashlib.sha256(figure.encode()).hexdigest(),
                         "b88642f8aec0e062beebdc8c98e2e4ac332170044b1dc128e27baae6535f5590")

    def test_scim_patch_example_is_json_boolean_not_string(self):
        text = (SOURCE / "md" / "17" / "17.7.md").read_text(encoding="utf-8")
        body = json.loads(re.search(r"```json\n([\s\S]*?)\n```", text).group(1))
        self.assertEqual(body["schemas"], ["urn:ietf:params:scim:api:messages:2.0:PatchOp"])
        self.assertEqual(body["Operations"], [{"op": "replace", "path": "active", "value": False}])

    def test_actual_javascript_guard_with_fake_windows_no_network(self):
        text = (SOURCE / "md" / "17" / "17.3.md").read_text(encoding="utf-8")
        snippet = re.search(r"```javascript\n([\s\S]*?)\n```", text).group(1)
        node = shutil.which("node")
        self.assertIsNotNone(node, "需要本机 Node，仅执行消息纯函数，不启动浏览器或服务")
        harness = r'''
const fs = require('node:fs');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const context = {};
vm.createContext(context);
vm.runInContext(fs.readFileSync(0, 'utf8'), context);
const child = {};
const valid = {origin:'http://localhost:8100', source:child,
  data:{type:'order-context',version:1,requestId:'R-17',orderId:'O-17'}};
assert.equal(context.acceptContext(valid, child, 'R-17').orderId, 'O-17');
for (const event of [
 {...valid,origin:'http://localhost:8101'}, {...valid,source:{}},
 {...valid,origin:'null'}, {...valid,data:{...valid.data,version:2}},
 {...valid,data:{...valid.data,requestId:'R-old'}},
 {...valid,data:{...valid.data,orderId:17}},
 {...valid,data:{...valid.data,token:'not-allowed'}},
 {...valid,data:null}, {...valid,data:[]}]) {
 assert.equal(context.acceptContext(event, child, 'R-17'), null);
}
assert.equal(context.acceptContext(valid, child, 'R-new'), null);
console.log('postMessage guard: passed (no browser/network)');
'''
        result = subprocess.run([node, "-e", harness], input=snippet, text=True,
                                encoding="utf-8", capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("passed", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
