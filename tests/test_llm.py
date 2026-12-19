import json

import pytest
from pydantic import SecretStr

from tests.conftest import (
    FakeOpenAI,
    batch_json,
    make_item,
    make_llm,
    status_error,
    timeout_error,
)
from vocab_agent.config import Config, ConfigError
from vocab_agent.llm import (
    MODE_PROMPT,
    LLMClient,
    LLMError,
    extract_json,
)


def test_success_first_try_uses_json_schema_and_single_model(config):
    llm, fake = make_llm(config, [batch_json("dennoch", "zumal")])
    result = llm.generate(5, ["bereits"])
    assert [i.lemma for i in result.items] == ["dennoch", "zumal"]
    call = fake.calls[0]
    assert call["model"] == "test/model:free"
    assert call["response_format"]["type"] == "json_schema"
    assert "models" not in call and "route" not in call  # never multi-model fallback
    assert "bereits" in call["messages"][1]["content"]  # avoid-list passed to the model


def test_429_respects_retry_after(config):
    sleeps = []
    fake = FakeOpenAI([status_error(429, headers={"retry-after": "7"}), batch_json("dennoch")])
    llm = LLMClient(config, client=fake, sleep=sleeps.append)
    assert llm.generate(5, []).items
    assert sleeps == [7.0]


def test_429_without_header_uses_bounded_backoff(config):
    sleeps = []
    fake = FakeOpenAI([status_error(429)] * 4)
    llm = LLMClient(config, client=fake, sleep=sleeps.append, max_attempts=4)
    with pytest.raises(LLMError):
        llm.generate(5, [])
    assert len(fake.calls) == 4
    assert len(sleeps) == 3
    assert sleeps[0] < sleeps[1] < sleeps[2] <= 61.5


def test_429_with_huge_retry_after_gives_up_immediately(config):
    fake = FakeOpenAI([status_error(429, headers={"retry-after": "86400"})])
    llm = LLMClient(config, client=fake, sleep=lambda s: pytest.fail("should not sleep"))
    with pytest.raises(LLMError, match="Retry-After"):
        llm.generate(5, [])


def test_timeout_and_5xx_are_retried(config):
    llm, fake = make_llm(config, [timeout_error(), status_error(502), batch_json("dennoch")])
    assert llm.generate(5, []).items
    assert len(fake.calls) == 3


def test_malformed_json_retried_then_fails(config):
    llm, fake = make_llm(config, ["not json at all", '{"items": 5}', "", "```json\n{oops```"])
    with pytest.raises(LLMError, match="4 attempts"):
        llm.generate(5, [])
    assert len(fake.calls) == 4


def test_invalid_items_discarded_valid_kept(config):
    payload = json.dumps(
        {
            "items": [
                make_item("dennoch"),
                make_item("bad", meaning=""),
                make_item("Dennoch"),  # in-batch duplicate lemma
                "garbage",
            ]
        }
    )
    llm, _ = make_llm(config, [payload])
    result = llm.generate(5, [])
    assert [i.german for i in result.items] == ["dennoch"]
    assert len(result.rejected) == 3


def test_structured_output_fallback_chain(config):
    rejection = status_error(400, "response_format json_schema is not supported by this model")
    rejection2 = status_error(400, "json mode / response_format not supported")
    llm, fake = make_llm(config, [rejection, rejection2, "Here you go:\n" + batch_json("dennoch")])
    result = llm.generate(5, [])
    assert result.items and result.mode == MODE_PROMPT
    assert fake.calls[0]["response_format"]["type"] == "json_schema"
    assert fake.calls[1]["response_format"]["type"] == "json_object"
    assert "response_format" not in fake.calls[2]
    assert "ONLY the raw JSON" in fake.calls[2]["messages"][1]["content"]
    assert {c["model"] for c in fake.calls} == {"test/model:free"}  # model never changes
    # The working mode is remembered for the next request.
    fake.chat.completions.responses.append(batch_json("zumal"))
    llm.generate(5, [])
    assert "response_format" not in fake.calls[3]


def test_auth_error_not_retried(config):
    llm, fake = make_llm(config, [status_error(401)])
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        llm.generate(5, [])
    assert len(fake.calls) == 1


def test_extract_json_tolerates_fences_and_lists():
    assert extract_json('```json\n{"items": []}\n```') == {"items": []}
    assert extract_json('[{"a": 1}]') == {"items": [{"a": 1}]}


# ---- free-only guard ------------------------------------------------------
def test_free_guard_rejects_paid_model(config):
    paid = config.model_copy(update={"llm_model": "openai/gpt-5"})
    with pytest.raises(ConfigError, match="not a free model"):
        LLMClient(paid, client=FakeOpenAI([]))


def test_free_guard_override(config):
    paid = config.model_copy(update={"llm_model": "openai/gpt-5", "allow_paid_models": True})
    LLMClient(paid, client=FakeOpenAI([]))


def test_free_guard_rejects_router_alias():
    cfg = Config(llm_api_key=SecretStr("x"), llm_model="openrouter/auto")
    with pytest.raises(ConfigError):
        cfg.check_free_model_guard()
