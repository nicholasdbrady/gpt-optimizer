"""Runtime isolation, validation, and structured-output tests."""

from __future__ import annotations

import asyncio
import gc
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import warnings

import pytest
from copilot import ModelCapabilities, ModelInfo, ModelLimits, ModelSupports
from copilot.session_events import AssistantMessageData

from gpt_optimizer.config import ConfigurationError, RuntimeConfig
from gpt_optimizer.models import Issues
from gpt_optimizer.runtime import (
    CopilotRuntime,
    RuntimeConfigurationError,
    RuntimeResponseError,
)


def _model(
    model_id: str = "gpt-5.6-sol",
    efforts: list[str] | None = None,
    context: int = 1_050_000,
) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        name=model_id,
        capabilities=ModelCapabilities(
            supports=ModelSupports(reasoning_effort=True),
            limits=ModelLimits(max_context_window_tokens=context),
        ),
        supported_reasoning_efforts=efforts or ["high"],
    )


def test_model_discovery_validates_all_overrides():
    runtime = CopilotRuntime(RuntimeConfig())
    client = MagicMock()
    client.list_models = AsyncMock(return_value=[_model()])
    runtime._client = client

    asyncio.run(runtime._validate_models())


def test_invalid_context_and_timeout_are_rejected():
    with pytest.raises(ConfigurationError, match="context tier"):
        RuntimeConfig(context_tier="unsupported").validate_inputs()
    with pytest.raises(ConfigurationError, match="finite"):
        RuntimeConfig(timeout=float("nan")).validate_inputs()


@pytest.mark.parametrize(
    ("field", "environment", "environment_value", "message"),
    [
        (
            "execution_model",
            "OPTIMIZER_MODEL",
            "environment-model",
            "execution model",
        ),
        (
            "target_model",
            "OPTIMIZER_TARGET_MODEL",
            "environment-target",
            "target model",
        ),
        (
            "reasoning_effort",
            "OPTIMIZER_REASONING_EFFORT",
            "high",
            "reasoning effort",
        ),
        (
            "context_tier",
            "OPTIMIZER_CONTEXT_TIER",
            "default",
            "context tier",
        ),
    ],
)
def test_explicit_empty_overrides_do_not_fall_back(
    monkeypatch, field, environment, environment_value, message
):
    monkeypatch.setenv(environment, environment_value)

    with pytest.raises(ConfigurationError, match=message):
        RuntimeConfig.from_overrides(**{field: ""})


def test_unsupported_effort_fails_without_fallback():
    runtime = CopilotRuntime(
        RuntimeConfig(reasoning_effort="medium")
    )
    client = MagicMock()
    client.list_models = AsyncMock(return_value=[_model(efforts=["high"])])
    runtime._client = client

    with pytest.raises(RuntimeConfigurationError, match="medium"):
        asyncio.run(runtime._validate_models())


def test_missing_target_model_fails_without_fallback():
    runtime = CopilotRuntime(
        RuntimeConfig(target_model="missing-model")
    )
    client = MagicMock()
    client.list_models = AsyncMock(return_value=[_model()])
    runtime._client = client

    with pytest.raises(RuntimeConfigurationError, match="target model"):
        asyncio.run(runtime._validate_models())


def test_session_is_tool_disabled_and_disconnected():
    runtime = CopilotRuntime(RuntimeConfig())
    session = MagicMock()
    session.send_and_wait = AsyncMock(
        return_value=SimpleNamespace(
            data=AssistantMessageData(
                content='{"has_issues":false,"issues":[]}',
                message_id="1",
            )
        )
    )
    session.disconnect = AsyncMock()
    client = MagicMock()
    client.create_session = AsyncMock(return_value=session)
    runtime._client = client

    raw = asyncio.run(runtime._invoke("system", "input"))

    assert raw.startswith("{")
    kwargs = client.create_session.call_args.kwargs
    assert kwargs["tools"] == []
    assert kwargs["available_tools"] == []
    assert kwargs["enable_session_store"] is False
    assert kwargs["enable_skills"] is False
    assert kwargs["enable_config_discovery"] is False
    assert kwargs["enable_file_hooks"] is False
    assert kwargs["enable_host_git_operations"] is False
    assert kwargs["mcp_oauth_token_storage"] == "in-memory"
    session.disconnect.assert_awaited_once()


def test_target_model_is_injected_into_agent_prompt():
    runtime = CopilotRuntime(RuntimeConfig(target_model="target-model"))
    runtime._invoke = AsyncMock(
        return_value='{"has_issues":false,"issues":[]}'
    )

    result = asyncio.run(
        runtime._run_structured("Check prompt", "input", Issues)
    )

    assert result == Issues.no_issues()
    system = runtime._invoke.call_args.args[0]
    assert "target-model" in system


def test_malformed_output_gets_only_one_fresh_repair():
    runtime = CopilotRuntime(RuntimeConfig())
    runtime._invoke = AsyncMock(side_effect=["bad", "still bad"])

    with pytest.raises(RuntimeResponseError, match="one repair"):
        asyncio.run(runtime._run_structured("Check", "input", Issues))

    assert runtime._invoke.await_count == 2


def test_absent_assistant_response_fails_closed():
    with pytest.raises(RuntimeResponseError, match="no assistant message"):
        CopilotRuntime._assistant_content(None)


def test_normal_close_unregisters_atexit_callback():
    with patch("gpt_optimizer.runtime.atexit.register") as register, patch(
        "gpt_optimizer.runtime.atexit.unregister"
    ) as unregister:
        runtime = CopilotRuntime(RuntimeConfig())
        callback = runtime._atexit_callback

        register.assert_called_once_with(callback)
        runtime.close()

        unregister.assert_called_once_with(callback)
        assert runtime._atexit_callback is None
        runtime.close()
        unregister.assert_called_once()


def test_close_cleans_up_when_client_stop_fails():
    runtime = CopilotRuntime(RuntimeConfig())
    runtime._base_directory.mkdir(parents=True)
    (runtime._base_directory / "state").write_text(
        "ephemeral", encoding="utf-8"
    )
    ready = threading.Event()

    def run_loop():
        loop = asyncio.new_event_loop()
        runtime._loop = loop
        ready.set()
        loop.run_forever()
        loop.close()

    thread = threading.Thread(target=run_loop, daemon=True)
    runtime._thread = thread
    thread.start()
    ready.wait()
    client = MagicMock()
    client.stop = AsyncMock(side_effect=RuntimeError("stop failed"))
    client.force_stop = AsyncMock()
    runtime._client = client

    with pytest.raises(RuntimeError, match="stop failed"):
        runtime.close()

    assert not thread.is_alive()
    assert not runtime._base_directory.exists()
    client.force_stop.assert_awaited_once()
    runtime.close()


def test_stop_timeout_drains_tasks_and_forces_cleanup():
    runtime = CopilotRuntime(RuntimeConfig(timeout=0.2))
    runtime._MAX_STOP_TIMEOUT = 0.01
    runtime._MAX_FORCED_CLEANUP_TIMEOUT = 0.4
    runtime._base_directory.mkdir(parents=True)
    (runtime._base_directory / "state").write_text(
        "ephemeral", encoding="utf-8"
    )
    ready = threading.Event()
    loop_errors: list[dict] = []

    def run_loop():
        loop = asyncio.new_event_loop()
        loop.set_exception_handler(
            lambda _loop, context: loop_errors.append(context)
        )
        runtime._loop = loop
        ready.set()
        loop.run_forever()
        loop.close()

    thread = threading.Thread(target=run_loop, daemon=True)
    runtime._thread = thread
    thread.start()
    ready.wait()

    background_started = threading.Event()
    background_tasks: list[asyncio.Task] = []

    async def background_task():
        background_started.set()
        await asyncio.Event().wait()

    async def hanging_stop():
        background_tasks.append(asyncio.create_task(background_task()))
        await asyncio.Event().wait()

    client = MagicMock()
    client.stop = hanging_stop
    client.force_stop = AsyncMock()
    runtime._client = client

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        with pytest.raises(TimeoutError):
            runtime.close()
        gc.collect()

    assert background_started.is_set()
    client.force_stop.assert_awaited_once()
    assert not thread.is_alive()
    assert not runtime._base_directory.exists()
    assert not asyncio.all_tasks(runtime._loop)
    assert not any(
        "Task was destroyed but it is pending" in context.get("message", "")
        for context in loop_errors
    ), loop_errors
    assert not any(
        "was never awaited" in str(warning.message) for warning in captured
    )
    runtime.close()
