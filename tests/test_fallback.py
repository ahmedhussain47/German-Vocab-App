"""Client-side model fallback (LLM_FALLBACK_MODELS) and the free-only guard on the list."""

from __future__ import annotations

import logging

import pytest
from pydantic import SecretStr

from tests.conftest import (
    FakeOpenAI,
    batch_json,
    make_agent,
    status_error,
    timeout_error,
)
from vocab_agent.config import Config, ConfigError, load_config
from vocab_agent.llm import FALLBACK_MAX_ATTEMPTS, MODE_JSON_OBJECT, LLMClient, LLMError

PRIMARY = "test/model:free"
FB1 = "fallback/one:free"
FB2 = "fallback/two:free"


@pytest.fixture
def chain_config(config) -> Config:
    return config.model_copy(update={"llm_fallback_models": [FB1, FB2]})


def make(cfg, responses, **kw):
    fake = FakeOpenAI(responses)
    kw.setdefault("sleep", lambda _s: None)
    return LLMClient(cfg, client=fake, **kw), fake


def models_called(fake) -> list[str]:
    return [c["model"] for c in fake.calls]


# ---- fallback behaviour ------------------------------------------------------
def test_primary_success_never_touches_fallbacks(chain_config):
    llm, fake = make(chain_config, [batch_json("dennoch")])
    result = llm.generate(5, [])
    assert result.model == PRIMARY
    assert models_called(fake) == [PRIMARY]


def test_429_after_retries_falls_back_to_next_model(chain_config):
    llm, fake = make(chain_config, [status_error(429)] * 4 + [batch_json("dennoch")])
    result = llm.generate(5, [])
    assert result.model == FB1
    assert models_called(fake) == [PRIMARY] * 4 + [FB1]


def test_5xx_after_retries_falls_back(chain_config):
    llm, _fake = make(chain_config, [status_error(502)] * 4 + [batch_json("dennoch")])
    assert llm.generate(5, []).model == FB1


def test_timeouts_after_retries_fall_back(chain_config):
    llm, _ = make(chain_config, [timeout_error()] * 4 + [batch_json("dennoch")])
    assert llm.generate(5, []).model == FB1


def test_provider_400_falls_back_immediately_without_retry(chain_config):
    degraded = status_error(400, "Provider returned error: DEGRADED function cannot be invoked")
    llm, fake = make(chain_config, [degraded, batch_json("dennoch")])
    assert llm.generate(5, []).model == FB1
    assert models_called(fake) == [PRIMARY, FB1]


def test_model_not_found_falls_back(chain_config):
    llm, fake = make(chain_config, [status_error(404), batch_json("dennoch")])
    assert llm.generate(5, []).model == FB1
    assert models_called(fake) == [PRIMARY, FB1]


def test_huge_retry_after_falls_back_without_sleeping(chain_config):
    llm, _fake = make(
        chain_config,
        [status_error(429, headers={"retry-after": "86400"}), batch_json("dennoch")],
        sleep=lambda _s: pytest.fail("should not sleep"),
    )
    assert llm.generate(5, []).model == FB1


def test_auth_error_is_fatal_and_does_not_fall_back(chain_config):
    llm, fake = make(chain_config, [status_error(401)])
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        llm.generate(5, [])
    assert models_called(fake) == [PRIMARY]


def test_fallback_models_get_fewer_attempts(chain_config):
    responses = [status_error(429)] * (4 + FALLBACK_MAX_ATTEMPTS) + [batch_json("dennoch")]
    llm, fake = make(chain_config, responses)
    assert llm.generate(5, []).model == FB2
    assert models_called(fake) == [PRIMARY] * 4 + [FB1] * FALLBACK_MAX_ATTEMPTS + [FB2]


def test_all_models_failing_raises_with_each_reason(chain_config):
    responses = [status_error(429)] * 4 + [status_error(503)] * 2 + [status_error(400)]
    llm, fake = make(chain_config, responses)
    with pytest.raises(LLMError) as exc:
        llm.generate(5, [])
    text = str(exc.value)
    assert "All 3 models failed" in text
    assert PRIMARY in text and FB1 in text and FB2 in text
    assert len(fake.calls) == 7


def test_every_request_names_exactly_one_model(chain_config):
    llm, fake = make(chain_config, [status_error(429)] * 4 + [batch_json("dennoch")])
    llm.generate(5, [])
    for call in fake.calls:
        assert isinstance(call["model"], str)
        assert "models" not in call and "route" not in call
        assert not call["model"].startswith("~")


def test_time_budget_stops_the_chain(chain_config):
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    def slow_429_then_ok():
        # each primary attempt "takes" 100 s of wall time
        now[0] += 100
        return status_error(429)

    class SlowFake(FakeOpenAI):
        def __init__(self):
            super().__init__([])
            self.chat.completions.create = self._create

        def _create(self, **kwargs):
            self.chat.completions.calls.append(kwargs)
            raise slow_429_then_ok()

    fake = SlowFake()
    llm = LLMClient(
        chain_config, client=fake, sleep=sleep, monotonic=lambda: now[0], budget_seconds=250
    )
    with pytest.raises(LLMError, match="budget"):
        llm.generate(5, [])
    assert now[0] < 250 + 100  # never starts a request after the budget is spent
    assert FB2 not in models_called(fake)


def test_request_timeout_is_capped_by_remaining_budget(chain_config):
    llm, fake = make(chain_config, [batch_json("dennoch")], budget_seconds=30)
    llm.generate(5, [])
    assert fake.calls[0]["timeout"] <= 30


def test_structured_output_mode_is_tracked_per_model(chain_config):
    rejection = status_error(400, "response_format json_schema is not supported")
    llm, fake = make(chain_config, [rejection] + [status_error(429)] * 4 + [batch_json("dennoch")])
    result = llm.generate(5, [])
    assert result.model == FB1
    assert llm.mode_for(PRIMARY) == MODE_JSON_OBJECT
    assert fake.calls[-1]["response_format"]["type"] == "json_schema"  # FB1 starts fresh


def test_agent_records_and_logs_the_model_that_produced_the_batch(chain_config, db, caplog):
    agent, _clock, _fake = make_agent(
        chain_config, db, llm_responses=[status_error(429)] * 4 + [batch_json("dennoch", "zumal")]
    )
    with caplog.at_level(logging.INFO):
        added = agent.refill_queue(max_requests=1, force=True)
    assert added == 2
    assert db.next_pending().llm_model == FB1
    assert any(
        FB1 in r.getMessage() and "generated 2 valid items" in r.getMessage()
        for r in caplog.records
    )


def test_refill_with_every_model_down_keeps_queue_and_does_not_raise(chain_config, db):
    agent, _clock, _fake = make_agent(
        chain_config, db, llm_responses=[status_error(429)] * 4 + [status_error(400)] * 2
    )
    assert agent.refill_queue(max_requests=1, force=True) == 0


# ---- free-only guard on the list -----------------------------------------------
def test_guard_rejects_paid_model_in_fallback_list(config):
    cfg = config.model_copy(update={"llm_fallback_models": [FB1, "openai/gpt-5"]})
    with pytest.raises(ConfigError, match=r"LLM_FALLBACK_MODELS.*gpt-5.*not a free model"):
        cfg.check_free_model_guard()
    with pytest.raises(ConfigError):
        LLMClient(cfg, client=FakeOpenAI([]))


def test_preflight_reports_paid_fallback(config, db):
    cfg = config.model_copy(update={"llm_fallback_models": ["anthropic/some-model"]})
    agent, _clock, _fake = make_agent(config, db)
    agent.config = cfg
    assert any("LLM_FALLBACK_MODELS" in p for p in agent.preflight())


@pytest.mark.parametrize(
    ("primary", "fallbacks"),
    [("~google/gemma-latest:free", []), (PRIMARY, ["~anthropic/claude-latest"])],
)
@pytest.mark.parametrize("allow_paid", [False, True])
def test_guard_always_rejects_tilde_aliases(config, primary, fallbacks, allow_paid):
    cfg = config.model_copy(
        update={
            "llm_model": primary,
            "llm_fallback_models": fallbacks,
            "allow_paid_models": allow_paid,
        }
    )
    with pytest.raises(ConfigError, match="alias"):
        cfg.check_free_model_guard()


def test_guard_rejects_router_in_fallback_list(config):
    cfg = config.model_copy(update={"llm_fallback_models": ["openrouter/auto"]})
    with pytest.raises(ConfigError):
        cfg.check_free_model_guard()


def test_paid_fallback_allowed_only_with_explicit_override(config):
    cfg = config.model_copy(
        update={"llm_fallback_models": ["openai/gpt-5"], "allow_paid_models": True}
    )
    cfg.check_free_model_guard()


def test_all_free_list_passes(chain_config):
    chain_config.check_free_model_guard()
    assert LLMClient(chain_config, client=FakeOpenAI([])).models == [PRIMARY, FB1, FB2]


# ---- parsing ----------------------------------------------------------------
def test_load_config_parses_fallback_list(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        f"LLM_API_KEY=sk-or-v1-x\nLLM_MODEL={PRIMARY}\n"
        f"LLM_FALLBACK_MODELS= {FB1} , ,{FB2},{PRIMARY},{FB1}\n",
        encoding="utf-8",
    )
    for var in ("LLM_MODEL", "LLM_FALLBACK_MODELS"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config(str(env))
    assert cfg.llm_fallback_models == [FB1, FB2, PRIMARY, FB1]
    assert cfg.model_chain == [PRIMARY, FB1, FB2]  # order kept, duplicates dropped


def test_no_fallback_list_means_single_model():
    cfg = Config(llm_api_key=SecretStr("sk-or-v1-x"), llm_model=PRIMARY)
    assert cfg.model_chain == [PRIMARY]


def test_hung_request_is_abandoned_and_next_model_used(chain_config):
    """OpenRouter keep-alive whitespace can stall a response forever; the hard limit wins."""
    import threading
    import time as _time

    release = threading.Event()

    class HangingThenOk(FakeOpenAI):
        def __init__(self):
            super().__init__([batch_json("dennoch")])
            self._orig = self.chat.completions.create
            self.chat.completions.create = self._create

        def _create(self, **kwargs):
            if kwargs["model"] == PRIMARY:
                self.chat.completions.calls.append(kwargs)
                release.wait(30)  # hangs far beyond the limit
                return None
            return self._orig(**kwargs)

    cfg = chain_config.model_copy(update={"llm_timeout_seconds": 5})
    fake = HangingThenOk()
    llm = LLMClient(cfg, client=fake, sleep=lambda _s: None, budget_seconds=1.5)
    started = _time.monotonic()
    try:
        result = llm.generate(5, [])
    finally:
        release.set()
    assert result.model == FB1
    assert models_called(fake) == [PRIMARY, FB1]  # the hung model is not retried
    assert _time.monotonic() - started < 5
