"""Synchronous, fail-closed facade over the asynchronous GitHub Copilot SDK."""

from __future__ import annotations

import asyncio
import atexit
import json
from pathlib import Path
import shutil
import threading
import uuid
from concurrent.futures import Future
from typing import Callable, TypeVar

from copilot import CopilotClient, ModelInfo
from copilot.rpc import PermissionDecisionReject
from copilot.session_events import AssistantMessageData, SessionEvent
from pydantic import BaseModel, ValidationError

from .config import RuntimeConfig


T = TypeVar("T", bound=BaseModel)


class CopilotRuntimeError(RuntimeError):
    """Base error for Copilot runtime failures."""


class RuntimeConfigurationError(CopilotRuntimeError):
    """Raised when a requested runtime option is not supported."""


class RuntimeResponseError(CopilotRuntimeError):
    """Raised when Copilot does not return the required structured response."""


def _reject_permission(
    _request: object, _invocation: dict[str, str]
) -> PermissionDecisionReject:
    return PermissionDecisionReject(
        feedback="This optimizer session is tool-disabled."
    )


class CopilotRuntime:
    """One lazy SDK client on a dedicated event-loop thread.

    Calls are safe from worker threads. Every agent invocation receives a fresh,
    isolated, tool-disabled session.
    """

    _MAX_STOP_TIMEOUT = 10.0
    _MAX_FORCED_CLEANUP_TIMEOUT = 10.0

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._base_directory = (
            Path(__file__).resolve().parent.parent
            / ".copilot-optimizer-state"
            / uuid.uuid4().hex
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: CopilotClient | None = None
        self._start_future: Future | None = None
        self._validation_future: Future | None = None
        self._lock = threading.Lock()
        self._started = False
        self._validated = False
        self._closed = False
        self._atexit_callback: Callable[[], None] | None = self.close
        atexit.register(self._atexit_callback)

    def _ensure_started(self) -> None:
        with self._lock:
            if self._closed:
                raise CopilotRuntimeError("Copilot runtime is closed")
            if not self._started:
                ready = threading.Event()

                def run_loop() -> None:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    self._loop = loop
                    ready.set()
                    loop.run_forever()
                    loop.close()

                self._thread = threading.Thread(
                    target=run_loop,
                    name="copilot-optimizer-runtime",
                    daemon=True,
                )
                self._thread.start()
                ready.wait()
                self._started = True
            if self._start_future is None:
                self._start_future = self._submit(self._start_client())
            start_future = self._start_future
        start_future.result(timeout=self.config.timeout)

    async def _start_client(self) -> None:
        if self._client is not None:
            return
        client = CopilotClient(
            mode="empty",
            base_directory=str(self._base_directory),
            use_logged_in_user=True,
            enable_remote_sessions=False,
            session_idle_timeout_seconds=max(1, int(self.config.timeout)),
        )
        self._client = client
        await client.start()

    def _submit(self, coroutine: object) -> Future:
        loop = self._loop
        if loop is None:
            raise CopilotRuntimeError("Copilot runtime event loop did not start")
        if not asyncio.iscoroutine(coroutine):
            raise TypeError("runtime submission must be a coroutine")
        return asyncio.run_coroutine_threadsafe(coroutine, loop)

    def validate(self) -> None:
        self._ensure_started()
        with self._lock:
            if self._validated:
                return
            if self._validation_future is None:
                self._validation_future = self._submit(
                    self._validate_models()
                )
            validation_future = self._validation_future
        validation_future.result(timeout=self.config.timeout)
        with self._lock:
            self._validated = True

    async def _validate_models(self) -> None:
        client = self._require_client()
        models = await client.list_models()
        by_id = {model.id: model for model in models}
        execution = by_id.get(self.config.execution_model)
        if execution is None:
            raise RuntimeConfigurationError(
                f"execution model '{self.config.execution_model}' is not available"
            )
        if self.config.target_model not in by_id:
            raise RuntimeConfigurationError(
                f"target model '{self.config.target_model}' is not available"
            )
        self._validate_effort(execution)
        self._validate_context_tier(execution)

    def _validate_effort(self, model: ModelInfo) -> None:
        supports_effort = model.capabilities.supports.reasoning_effort
        supported = model.supported_reasoning_efforts or []
        if not supports_effort or self.config.reasoning_effort not in supported:
            choices = ", ".join(supported) if supported else "none"
            raise RuntimeConfigurationError(
                f"reasoning effort '{self.config.reasoning_effort}' is not supported "
                f"by '{model.id}' (supported: {choices})"
            )

    def _validate_context_tier(self, model: ModelInfo) -> None:
        if self.config.context_tier == "default":
            return
        maximum = model.capabilities.limits.max_context_window_tokens
        if maximum is None or maximum < 128_000:
            raise RuntimeConfigurationError(
                f"context tier 'long_context' is not supported by '{model.id}'"
            )

    def run_structured(
        self,
        *,
        instructions: str,
        user_input: str,
        output_type: type[T],
    ) -> T:
        self.validate()
        future = self._submit(
            self._run_structured(instructions, user_input, output_type)
        )
        return future.result(timeout=self.config.timeout * 3)

    async def _run_structured(
        self,
        instructions: str,
        user_input: str,
        output_type: type[T],
    ) -> T:
        schema = json.dumps(output_type.model_json_schema(), separators=(",", ":"))
        system = (
            f"{instructions}\n\n"
            f"# Target model\nEvery judgment and rewrite must optimize for "
            f"`{self.config.target_model}`.\n\n"
            "# Required response\nReturn exactly one JSON object and no markdown, "
            f"matching this JSON Schema: {schema}"
        )
        raw = await self._invoke(system, user_input)
        try:
            return output_type.model_validate_json(raw)
        except ValidationError as first_error:
            repair_system = (
                "Repair malformed structured output. Preserve its intended content. "
                "Return exactly one JSON object and no markdown matching this JSON "
                f"Schema: {schema}. Target model context: "
                f"{self.config.target_model}."
            )
            repair_input = json.dumps(
                {"malformed_output": raw, "validation_error": str(first_error)}
            )
            repaired = await self._invoke(repair_system, repair_input)
            try:
                return output_type.model_validate_json(repaired)
            except ValidationError as second_error:
                raise RuntimeResponseError(
                    "Copilot returned invalid structured output after one repair retry"
                ) from second_error

    async def _invoke(self, system: str, user_input: str) -> str:
        client = self._require_client()
        session = await client.create_session(
            model=self.config.execution_model,
            reasoning_effort=self.config.reasoning_effort,
            context_tier=self.config.context_tier,
            tools=[],
            available_tools=[],
            on_permission_request=_reject_permission,
            system_message={"mode": "replace", "content": system},
            enable_session_telemetry=False,
            enable_citations=False,
            skip_custom_instructions=True,
            custom_agents_local_only=True,
            coauthor_enabled=False,
            manage_schedule_enabled=False,
            mcp_servers={},
            mcp_oauth_token_storage="in-memory",
            embedding_cache_storage="in-memory",
            enable_config_discovery=False,
            skip_embedding_retrieval=True,
            enable_on_demand_instruction_discovery=False,
            enable_file_hooks=False,
            enable_host_git_operations=False,
            enable_session_store=False,
            enable_skills=False,
            skill_directories=[],
            plugin_directories=[],
            instruction_directories=[],
            enable_mcp_apps=False,
            request_canvas_renderer=False,
            request_extensions=False,
            enable_managed_settings=False,
        )
        try:
            event = await session.send_and_wait(
                user_input, timeout=self.config.timeout
            )
        finally:
            await session.disconnect()
        return self._assistant_content(event)

    @staticmethod
    def _assistant_content(event: SessionEvent | None) -> str:
        if event is None or not isinstance(event.data, AssistantMessageData):
            raise RuntimeResponseError(
                "Copilot returned no assistant message for the agent call"
            )
        if not event.data.content.strip():
            raise RuntimeResponseError("Copilot returned an empty assistant message")
        return event.data.content

    def _require_client(self) -> CopilotClient:
        if self._client is None:
            raise CopilotRuntimeError("Copilot client is not connected")
        return self._client

    @staticmethod
    async def _drain_owned_tasks() -> None:
        current = asyncio.current_task()
        await asyncio.sleep(0)
        pending = [
            task
            for task in asyncio.all_tasks()
            if task is not current and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    @classmethod
    async def _force_stop_and_drain(cls, client: CopilotClient) -> None:
        force_error: BaseException | None = None
        try:
            await client.force_stop()
        except BaseException as exc:
            force_error = exc
        await cls._drain_owned_tasks()
        if force_error is not None:
            raise force_error

    def _force_cleanup_after_stop_failure(
        self,
        loop: asyncio.AbstractEventLoop,
        client: CopilotClient,
    ) -> BaseException | None:
        cleanup_timeout = min(
            max(self.config.timeout, 0.2),
            self._MAX_FORCED_CLEANUP_TIMEOUT,
        )
        phase_timeout = cleanup_timeout / 2
        recovery_future = asyncio.run_coroutine_threadsafe(
            self._force_stop_and_drain(client), loop
        )
        try:
            recovery_future.result(timeout=phase_timeout)
            return None
        except TimeoutError as exc:
            recovery_future.cancel()
            drain_future = asyncio.run_coroutine_threadsafe(
                self._drain_owned_tasks(), loop
            )
            try:
                drain_future.result(timeout=phase_timeout)
            except BaseException as drain_error:
                return BaseExceptionGroup(
                    "forced Copilot cleanup timed out",
                    [exc, drain_error],
                )
            return exc
        except BaseException as exc:
            return exc

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            atexit_callback = self._atexit_callback
            self._atexit_callback = None
            loop = self._loop
            thread = self._thread
            client = self._client
        if atexit_callback is not None:
            atexit.unregister(atexit_callback)

        stop_error: BaseException | None = None
        cleanup_error: BaseException | None = None
        try:
            if loop is not None and client is not None and loop.is_running():
                stop_future = asyncio.run_coroutine_threadsafe(
                    client.stop(), loop
                )
                try:
                    stop_future.result(
                        timeout=min(
                            self.config.timeout, self._MAX_STOP_TIMEOUT
                        )
                    )
                except BaseException as exc:
                    stop_future.cancel()
                    stop_error = exc
                    cleanup_error = (
                        self._force_cleanup_after_stop_failure(loop, client)
                    )
        finally:
            try:
                if loop is not None and loop.is_running():
                    try:
                        loop.call_soon_threadsafe(loop.stop)
                    except BaseException as exc:
                        if stop_error is None:
                            stop_error = exc
                if thread is not None and thread.is_alive():
                    try:
                        thread.join(timeout=10)
                    except BaseException as exc:
                        if stop_error is None:
                            stop_error = exc
                    if thread.is_alive() and stop_error is None:
                        stop_error = CopilotRuntimeError(
                            "Copilot runtime thread did not stop"
                        )
            finally:
                shutil.rmtree(self._base_directory, ignore_errors=True)
                try:
                    self._base_directory.parent.rmdir()
                except OSError:
                    pass

        if stop_error is not None:
            if cleanup_error is not None:
                stop_error.add_note(
                    f"Forced cleanup also reported: {cleanup_error!r}"
                )
            raise stop_error
        if cleanup_error is not None:
            raise cleanup_error
