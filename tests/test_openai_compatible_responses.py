"""Responses-only gateways: chat/completions refusal naming /responses
must retry once on the Responses protocol and remember it."""

import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from freefall.providers import openai_compatible as oc
from freefall.providers._http import _PooledClient
from freefall.providers.base import Message, ProviderError


def fake_sse(calls):
    async def _sse(url, *, headers, payload, **kwargs):
        calls.append((url, payload))
        if url.endswith("/chat/completions"):
            raise ProviderError(
                "HTTP 400 from gateway.example: only OpenAI Responses "
                "protocol (/v1/responses) is available (invalid_request_error)",
                status=400,
            )
        yield {"type": "response.output_text.delta", "delta": "你好"}
        yield {
            "type": "response.completed",
            "response": {"status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2}},
        }

    return _sse


class ResponsesFallbackTests(IsolatedAsyncioTestCase):
    def setUp(self):
        oc._RESPONSES_ONLY_BASES.clear()

    async def test_chat_refusal_retries_responses_and_remembers(self):
        calls = []
        provider = oc.OpenAICompatibleProvider("m", "k", "https://gateway.example/v1")
        with patch.object(oc, "sse_json", fake_sse(calls)):
            out = [t async for t in provider.stream([Message("user", "hi")])]
            self.assertEqual(out, ["你好"])
            self.assertTrue(calls[0][0].endswith("/v1/chat/completions"))
            self.assertTrue(calls[1][0].endswith("/v1/responses"))
            self.assertEqual(calls[1][1]["input"], [{"role": "user", "content": "hi"}])
            # Second turn goes straight to Responses.
            calls.clear()
            out = [t async for t in provider.stream([Message("user", "hi")])]
            self.assertEqual(out, ["你好"])
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0][0].endswith("/v1/responses"))

    async def test_responses_base_url_used_directly(self):
        calls = []
        provider = oc.OpenAICompatibleProvider("m", "k", "https://gateway.example/v1/responses")
        with patch.object(oc, "sse_json", fake_sse(calls)):
            out = [t async for t in provider.stream([Message("user", "hi")])]
        self.assertEqual(out, ["你好"])
        self.assertEqual(len(calls), 1)

    async def test_other_400_not_retried(self):
        async def _sse(url, **kwargs):
            raise ProviderError("HTTP 400 from gateway.example: bad model", status=400)
            yield  # pragma: no cover

        provider = oc.OpenAICompatibleProvider("m", "k", "https://gateway.example/v1")
        with patch.object(oc, "sse_json", _sse):
            with self.assertRaises(ProviderError):
                [t async for t in provider.stream([Message("user", "hi")])]


class NoProxyCrashTests(IsolatedAsyncioTestCase):
    async def test_ipv6_no_proxy_does_not_break_client_construction(self):
        # httpx trust_env raises InvalidURL on NO_PROXY="...,::1,[::1]";
        # the pooled client must not use trust_env at all.
        env = {"NO_PROXY": "localhost,127.0.0.1,::1,[::1]", "no_proxy": "localhost,::1,[::1]"}
        with patch.dict(os.environ, env, clear=False):
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                os.environ.pop(name, None)
            pooled = _PooledClient("https://gateway.example/v1")
            http, _route = pooled._make_client()
            await http.aclose()
