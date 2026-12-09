from types import SimpleNamespace

import pytest

from vllm_router.routers.routing_logic import (
    ConsistentHashRouter,
    PrefixAwareRouter,
    StaticHashRouter,
)
from vllm_router.utils import SingletonABCMeta


@pytest.fixture(autouse=True)
def isolated_routers(monkeypatch):
    monkeypatch.setattr(SingletonABCMeta, "_instances", {})


@pytest.mark.parametrize(
    "payload, prefix, cache_key",
    [
        (
            {
                "messages": [
                    {"role": "system", "content": "rules"},
                    {"role": "user", "content": "hi"},
                ]
            },
            "rules\nhi",
            "system:rules|user_0:hi",
        ),
        (
            {"system": "rules", "messages": [{"role": "user", "content": "hi"}]},
            "rules\nhi",
            "system:rules|user_0:hi",
        ),
        (
            {
                "system": [{"type": "text", "text": "rules"}],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hi"},
                            {"type": "image"},
                            {"type": "text", "text": "there"},
                        ],
                    }
                ],
            },
            "rules\nhi there",
            "system:rules|user_0:hi there",
        ),
        (
            {"instructions": "rules", "input": "hi"},
            "rules\nhi",
            "system:rules|user_0:hi",
        ),
        (
            {
                "instructions": "rules",
                "input": [
                    {
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "reply"}],
                    },
                    {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                    {"type": "text", "text": "again"},
                    {"role": "user", "content": "later"},
                ],
            },
            "rules\nreply\nhi\nagain\nlater",
            "system:rules|user_0:hi|user_1:again",
        ),
        ({"prompt": "hello"}, "hello", "prompt:hello"),
        ({"prompt": ["hello", "world"]}, "hello\nworld", "prompt:['hello', 'world']"),
    ],
)
async def test_prefix_affinity_and_first_user_turns(payload, prefix, cache_key):
    router = PrefixAwareRouter()
    endpoints = [SimpleNamespace(url="a")]
    await router.route_request(endpoints, {}, {}, None, payload)
    _, matching = await router.hashtrie.longest_prefix_match(prefix, {"a", "b"})
    assert matching == {"a"}
    assert ConsistentHashRouter()._extract_cache_key(payload, "id") == cache_key


def test_static_hash_keeps_legacy_prompt_key():
    assert (
        StaticHashRouter()._extract_payload_key({"prompt": "hi"}, "id") == "prompt:hi"
    )


@pytest.mark.parametrize("system", ["rules", [{"type": "text", "text": "rules"}]])
def test_static_hash_includes_anthropic_system(system):
    key = StaticHashRouter()._extract_payload_key
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert key({"messages": messages}, "id") == f"messages:{messages}"
    assert key({"messages": messages, "system": system}, "id") != key(
        {"messages": messages, "system": "other"}, "id"
    )


@pytest.mark.parametrize(
    "user_input",
    ["hi", [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]],
)
def test_static_hash_uses_full_responses_input_and_instructions(user_input):
    key = StaticHashRouter()._extract_payload_key
    payload = {"instructions": "rules", "input": user_input}
    assert key(payload, "one") == key(payload, "two")
    assert key(payload, "one") != key({**payload, "instructions": "other"}, "one")
    assert key(payload, "one") != key({**payload, "input": "different"}, "one")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"messages": []},
        {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
        {"input": [{"type": "function_call", "arguments": "{}"}]},
    ],
)
async def test_no_text_falls_back_to_request_id_or_available_replica(payload):
    assert ConsistentHashRouter()._extract_cache_key(payload, "id") == "id"
    assert StaticHashRouter()._extract_payload_key(payload, "id") == "id"
    endpoints = [SimpleNamespace(url="available")]
    assert (
        await PrefixAwareRouter().route_request(endpoints, {}, {}, None, payload)
        == "available"
    )
