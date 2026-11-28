"""Offline regression tests; no credentials or network access are required."""
import copy
import io
import json
import unittest
from unittest.mock import patch

import api_messages as api


PROVIDERS = ("chat", "responses", "anthropic")


def sse(data, event=""):
    prefix = f"event: {event}\n" if event else ""
    body = data if isinstance(data, str) else json.dumps(data)
    return f"{prefix}data: {body}\n\n".encode("utf-8")


def text_event(provider):
    if provider == "chat":
        return sse({"choices": [{"delta": {"content": "partial"}}]})
    if provider == "responses":
        return sse({"type": "response.output_text.delta", "delta": "partial"})
    return sse({"type": "content_block_delta", "delta": {"text": "partial"}})


class ApiMessagesTests(unittest.TestCase):
    def setUp(self):
        # Replace the mapping rather than inspecting or copying real credentials.
        self.environment = self.enterContext(patch.object(api.os, "environ", {}))
        self.urlopen = self.enterContext(
            patch.object(api, "urlopen", side_effect=AssertionError("network forbidden"))
        )

    def request(self, provider):
        return api.PreparedRequest(
            provider, "https://example.invalid/v1/test", {}, {"stream": True}, False
        )

    def mock_response(self, body):
        self.urlopen.side_effect = None
        self.urlopen.return_value = io.BytesIO(body)

    def test_chat_prepends_system_without_mutating_messages(self):
        messages = [{"role": "user", "content": "hello"}]
        original = copy.deepcopy(messages)
        request = api.prepare_request(
            "chat", "test-model", messages, system="Be concise", dry_run=True
        )
        self.assertEqual(request.payload["messages"], [
            {"role": "system", "content": "Be concise"}, *original
        ])
        self.assertEqual(messages, original)

    def test_chat_does_not_insert_empty_system(self):
        messages = [{"role": "user", "content": "hello"}]
        request = api.prepare_request("chat", "test-model", messages, dry_run=True)
        self.assertEqual(request.payload["messages"], messages)

    def test_dry_run_never_reads_api_key_or_opens_network(self):
        def read_environment(name, default=""):
            if name == "OPENAI_API_KEY":
                self.fail("dry-run read OPENAI_API_KEY")
            return default

        with patch.object(api.os, "environ") as environment:
            environment.get.side_effect = read_environment
            for provider in PROVIDERS:
                with self.subTest(provider=provider):
                    request = api.prepare_request(
                        provider, "test-model", [], dry_run=True
                    )
                    header = "x-api-key" if provider == "anthropic" else "Authorization"
                    self.assertEqual(request.headers[header], "<redacted>")
                    self.assertEqual(api.printable_request(request)["network"], "not-used")
                    with self.assertRaises(api.ApiError):
                        api.post_json(request, 1)
                    with self.assertRaises(api.ApiError):
                        api.stream_text(request, 1, lambda _: None)
        self.urlopen.assert_not_called()

    def test_live_request_still_requires_key(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider):
                with self.assertRaisesRegex(api.ApiError, "OPENAI_API_KEY is required"):
                    api.prepare_request(provider, "test-model", [])

    def test_iter_sse_emits_done_sentinel(self):
        self.assertEqual(list(api.iter_sse(io.BytesIO(sse("[DONE]")))), [("[DONE]", {})])

    def test_eof_without_completion_raises_even_after_partial_text(self):
        for provider in PROVIDERS:
            for partial in (False, True):
                with self.subTest(provider=provider, partial=partial):
                    self.mock_response(text_event(provider) if partial else b"")
                    deltas = []
                    with self.assertRaisesRegex(api.ApiError, "completion"):
                        api.stream_text(self.request(provider), 1, deltas.append)
                    self.assertEqual(deltas, ["partial"] if partial else [])

    def test_chat_finish_reason_is_not_a_done_marker(self):
        self.mock_response(text_event("chat") + sse({
            "choices": [{"delta": {}, "finish_reason": "stop"}]
        }))
        with self.assertRaises(api.ApiError):
            api.stream_text(self.request("chat"), 1, lambda _: None)

    def test_provider_terminal_events_accept_text_and_preserve_usage(self):
        usage = {"output_tokens": 1}
        tails = {
            "chat": sse({"choices": [], "usage": usage}) + sse("[DONE]"),
            "responses": sse(
                {"response": {"status": "completed", "usage": usage}},
                "response.completed",
            ),
            "anthropic": sse({"type": "message_delta", "usage": usage})
                + sse({"type": "message_stop"}, "message_stop"),
        }
        for provider, tail in tails.items():
            with self.subTest(provider=provider):
                self.mock_response(text_event(provider) + tail)
                deltas = []
                self.assertEqual(
                    api.stream_text(self.request(provider), 1, deltas.append),
                    ("partial", usage),
                )
                self.assertEqual(deltas, ["partial"])
                self.assertTrue(self.urlopen.return_value.closed)

    def test_terminal_events_allow_empty_text(self):
        terminals = {
            "chat": sse("[DONE]"),
            "responses": sse({"type": "response.completed", "response": {}}),
            "anthropic": sse({"type": "message_stop"}),
        }
        for provider, terminal in terminals.items():
            with self.subTest(provider=provider):
                self.mock_response(terminal)
                self.assertEqual(
                    api.stream_text(self.request(provider), 1, lambda _: self.fail("unexpected text")),
                    ("", None),
                )

    def test_done_marker_does_not_complete_other_providers(self):
        for provider in ("responses", "anthropic"):
            with self.subTest(provider=provider):
                self.mock_response(text_event(provider) + sse("[DONE]"))
                with self.assertRaises(api.ApiError):
                    api.stream_text(self.request(provider), 1, lambda _: None)

    def test_responses_stream_failure_is_sanitized_after_partial_text(self):
        for status in ("failed", "incomplete"):
            for named_event in (False, True):
                with self.subTest(status=status, named_event=named_event):
                    kind = f"response.{status}"
                    failure = {"response": {
                        "status": status,
                        "error": {"message": "PRIVATE_UPSTREAM_DETAIL"},
                        "incomplete_details": {"reason": "PRIVATE_UPSTREAM_DETAIL"},
                    }}
                    if not named_event:
                        failure["type"] = kind
                    self.mock_response(text_event("responses") + sse(
                        failure, kind if named_event else ""
                    ))
                    deltas = []
                    with self.assertRaises(api.ApiError) as caught:
                        api.stream_text(self.request("responses"), 1, deltas.append)
                    self.assertEqual(str(caught.exception), f"upstream response {status}")
                    self.assertEqual(deltas, ["partial"])

    def test_responses_json_failure_is_sanitized_despite_partial_text(self):
        for status in ("failed", "incomplete"):
            for structured_output in (False, True):
                with self.subTest(status=status, structured_output=structured_output):
                    response = {
                        "status": status,
                        "error": {"message": "PRIVATE_UPSTREAM_DETAIL"},
                        "incomplete_details": {"reason": "PRIVATE_UPSTREAM_DETAIL"},
                    }
                    if structured_output:
                        response["output"] = [{"type": "message", "content": [
                            {"type": "output_text", "text": "partial"}
                        ]}]
                    else:
                        response["output_text"] = "partial"
                    self.mock_response(json.dumps(response).encode("utf-8"))
                    parsed = api.post_json(self.request("responses"), 1)
                    with self.assertRaises(api.ApiError) as caught:
                        api.extract_text("responses", parsed)
                    self.assertEqual(str(caught.exception), f"upstream response {status}")

    def test_completed_responses_json_preserves_text_and_usage(self):
        response = {
            "status": "completed",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "complete"}
            ]}],
            "usage": {"output_tokens": 1},
        }
        self.mock_response(json.dumps(response).encode("utf-8"))
        self.assertEqual(
            api.extract_text("responses", api.post_json(self.request("responses"), 1)),
            ("complete", {"output_tokens": 1}),
        )


if __name__ == "__main__":
    unittest.main()
