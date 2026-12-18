"""LM Studio / LM Link adapter with direct HTTP inference and hardened SSH control."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import IO, Any, Literal, cast
from urllib.parse import urlsplit

try:
    import fcntl
except ImportError:  # pragma: no cover - local control is unsupported on Windows.
    fcntl = None  # type: ignore[assignment]

import httpx
from pydantic import Field, field_validator

from omlxc.domain.context import effective_context_limit
from omlxc.domain.models import DomainModel
from omlxc.domain.protocols import (
    AdapterCapability,
    AdapterError,
    AdapterErrorCode,
    CapabilitySnapshot,
    ChatMessage,
    ChatRequest,
    ChatResult,
    ChatToolCall,
    EmbeddingRequest,
    EmbeddingResult,
    LifecycleResult,
    ModelRuntime,
    ModelRuntimeState,
    OperationStatus,
    StreamEvent,
    StreamEventKind,
    StreamPhase,
    TokenUsage,
    ToolCallDelta,
    TuneRequest,
    TuneResult,
    TuneScope,
)

from .lmstudio_validation import (
    validate_known_hosts,
    validate_model_token,
    validate_target,
)
from .process import BoundedProcessRunner as _DefaultProcessRunner
from .process import (
    ProcessOutput,
    ProcessOutputLimitError,
    ProcessRunner,
    ProcessSpawnError,
    default_process_runner,
)
from .reasoning import ReasoningFilter
from .security import AdapterFailure
from .sse import SSEDecoder
from .tool_calls import parse_tool_call_deltas, parse_tool_calls, tools_payload

_default_process_runner = default_process_runner

_TIMEOUT = httpx.Timeout(connect=2.0, read=30.0, write=10.0, pool=2.0)
# 探针 chat 的独立短超时 (秒)。必须显著小于 backend 级 probe_timeout,
# 保证探针排队时 discover 仍能整体返回。测试可 monkeypatch。
_PROBE_CHAT_TIMEOUT = 5.0
DEFAULT_PROCESS_OUTPUT_LIMIT = 1024 * 1024
_UNSUPPORTED_STATUSES = frozenset({404, 405, 501})

def stable_instance_identifier(model_id: str) -> str:
    """Return a safe, deterministic LM Studio instance id for one model key."""
    digest = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:16]
    return f"omlxc-{digest}"


def _load_lock_path() -> Path:
    """Return the lock shared with the local-ops LM Studio loader."""
    return Path.home() / ".local/state/aictl/lms-load.lock"


def _acquire_load_lock(*, timeout_seconds: float = 5.0):
    if fcntl is None:
        raise RuntimeError("local LM Studio loading requires POSIX file locking")
    path = _load_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("LM Studio load lock is busy") from None
                time.sleep(0.1)
    except BaseException:
        handle.close()
        raise


def _release_load_lock(handle: IO[Any]) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


@asynccontextmanager
async def _local_load_lock():
    handle = await asyncio.to_thread(_acquire_load_lock)
    try:
        yield
    finally:
        await asyncio.to_thread(_release_load_lock, handle)

ControlAuthorizer = Callable[[str], Awaitable[None]]


class LmsPlatform(StrEnum):
    MACOS = "macos"
    WINDOWS = "windows"


class LmsLoadOptions(DomainModel):
    """Strictly typed subset of the documented ``lms load`` control flags."""

    context_length: int | None = Field(default=None, ge=1, le=2_000_000)
    parallel: int | None = Field(default=None, ge=1, le=64)
    ttl_seconds: int | None = Field(default=None, ge=1, le=2_592_000)
    identifier: str | None = None
    yes: Literal[True] = True

    @field_validator("identifier")
    @classmethod
    def validate_identifier(cls, value: str | None) -> str | None:
        if value is not None:
            validate_model_token(value, label="identifier")
        return value


@dataclass(frozen=True, slots=True)
class _ControlRow:
    model_id: str
    identifier: str
    context_length: int | None
    parallel: int | None
    ttl_seconds: int | None


def _mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    raw = cast(Mapping[object, object], value)
    return {str(key): item for key, item in raw.items()}


def _positive_int(value: object) -> int | None:
    """一个**严格**的正整数 —— ``bool`` 是 ``int`` 的子类，必须显式排除。

    ⚠ 形状不同的面给同一个语义字段时，这条判据是**唯一的防线**：
    一个 ``True`` 被当成 1 会把上下文上限变成 1（模型直接拒绝一切请求）。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _list(value: object) -> list[object] | None:
    return cast(list[object], value) if isinstance(value, list) else None


class LmStudioAdapter:
    """OpenAI-compatible LM Studio inference plus fail-closed ``lms`` control."""

    def __init__(
        self,
        *,
        backend_id: str,
        base_url: str,
        probe_model_id: str | Iterable[str] | None = None,
        generation_probe: bool = True,
        ssh_target: str | None = None,
        known_hosts_file: Path | None = None,
        lms_executable: str | None = None,
        local_control: bool = False,
        platform: LmsPlatform = LmsPlatform.MACOS,
        process_runner: ProcessRunner | None = None,
        control_authorizer: ControlAuthorizer | None = None,
        process_output_limit: int = DEFAULT_PROCESS_OUTPUT_LIMIT,
        load_options: LmsLoadOptions | None = None,
        placement_context_limits: Mapping[str, int] | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must use http or https")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("base_url must not contain userinfo")
        if parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise ValueError("base_url must not contain a query, fragment, or API path")
        if client is not None and transport is not None:
            raise ValueError("client and transport are mutually exclusive")
        if (ssh_target is None) != (known_hosts_file is None):
            raise ValueError("SSH target and known_hosts file must be configured together")
        if ssh_target is not None:
            validate_target(ssh_target)
            assert known_hosts_file is not None
            validate_known_hosts(known_hosts_file)
        probe_model_ids: frozenset[str] | None
        if probe_model_id is None:
            probe_model_ids = None
        elif isinstance(probe_model_id, str):
            validate_model_token(probe_model_id, label="probe model")
            probe_model_ids = frozenset({probe_model_id})
        else:
            candidates = tuple(probe_model_id)
            for candidate in candidates:
                validate_model_token(candidate, label="probe model")
            probe_model_ids = frozenset(candidates) if candidates else None

        self._backend_id = backend_id
        self._generation_probe = generation_probe
        self._base_url = httpx.URL(base_url.rstrip("/") + "/")
        self._probe_model_ids = probe_model_ids
        self._ssh_target = ssh_target
        self._known_hosts_file = known_hosts_file
        # ⚠⚠⚠ **本地控制**（§5.69）：LM Studio 就跑在本机时，`lms` **直跑**，
        # **不开 SSH 通道** ⇒ 不需要新的访问控制面。
        # ⚠ **默认关**：必须同时给出 `lms_executable`（绝对路径）**且** 由上层
        # 确认 `base_url` 是 loopback ⇒ 否则一律按「无控制通道」处理。
        self._lms_executable = lms_executable
        self._local_control = bool(local_control) and lms_executable is not None
        self._base_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._platform = LmsPlatform(platform)
        if process_output_limit <= 0:
            raise ValueError("process_output_limit must be positive")
        self._runner = process_runner or _DefaultProcessRunner(process_output_limit)
        self._control_authorizer = control_authorizer
        self._load_options = load_options or LmsLoadOptions()
        # ⚠⚠⚠ **逐落点的上下文声明**（§5.70）：键是 LM Studio 的模型 key
        # （= `placement.backend_model_id`，也就是 `lms load` 的那个实参），
        # 值是 `placement.context_limit`（**人为的刻意收紧**）。
        # ⚠ 为什么不用「后端级 min」：一个后端上有多条落点，各自有各的意图；
        #   拿后端级 min 去压所有模型 ⇒ 小的把大的拖死（实测：一个后端上
        #   8 条落点里最小声明 8194 ⇒ 全部模型都只能按 8194 加载）。
        self._placement_context_limits = dict(placement_context_limits or {})
        # ⚠ **实物真值**：原生面 `/api/v1/models` 的 `max_context_length`
        #   （= 模型的物理上限）⇒ 声明超过物理上限时按物理上限算（fail-closed）。
        #   每轮 inventory 刷新；原生面不可读时保持上一轮的已知值。
        self._native_contexts: dict[str, int] = {}
        # discover() 每轮刷新的"当前已加载模型"缓存。chat/stream_chat 据此
        # 在发送前对未加载模型内联受控加载, 消灭"裸 HTTP 直接触发 LM Studio
        # JIT (按全局 defaultContextLength, 本机曾被观察到 262144) 打穿内存"
        # 的竞态窗口 (2026-08-22 实测打到 1.5GB free)。
        # _loaded_cache_valid 区分"从未探测过"(无信息, 放行) 与
        # "探测过且当前无任何模型加载"(必须拦截), 空集本身有歧义。
        self._known_loaded_ids: frozenset[str] = frozenset()
        self._loaded_cache_valid = False
        self._clock = clock or (lambda: datetime.now(UTC))
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(transport=transport, trust_env=False)
        self._timeout = _TIMEOUT

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _url(self, path: str) -> httpx.URL:
        return self._base_url.join(path.removeprefix("/"))

    async def _send(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, object] | None = None,
    ) -> httpx.Response:
        try:
            return await self._client.request(
                method,
                self._url(path),
                json=payload,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.TIMEOUT,
                message="LM Studio request timed out",
                detail={},
                retryable=True,
                endpoint=path,
            ) from exc
        except httpx.TransportError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNREACHABLE,
                message="LM Studio transport is unreachable",
                detail={},
                retryable=True,
                endpoint=path,
            ) from exc

    @staticmethod
    def _json_object(response: httpx.Response, *, endpoint: str) -> dict[str, object]:
        if not response.content:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio returned an empty response",
                detail={},
                http_status=response.status_code,
                endpoint=endpoint,
            )
        try:
            parsed = cast(object, json.loads(response.content))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio returned non-JSON data",
                detail={},
                http_status=response.status_code,
                endpoint=endpoint,
            ) from exc
        if not isinstance(parsed, dict):
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio returned an unexpected JSON shape",
                detail={},
                http_status=response.status_code,
                endpoint=endpoint,
            )
        return cast(dict[str, object], parsed)

    @staticmethod
    def _http_error(response: httpx.Response, *, endpoint: str) -> AdapterFailure:
        code = (
            AdapterErrorCode.UNSUPPORTED
            if response.status_code in _UNSUPPORTED_STATUSES
            else AdapterErrorCode.BAD_RESPONSE
        )
        return AdapterFailure.from_detail(
            code=code,
            message=(
                "LM Studio endpoint is unsupported"
                if code is AdapterErrorCode.UNSUPPORTED
                else "LM Studio returned an HTTP error"
            ),
            detail={},
            retryable=response.status_code >= 500,
            http_status=response.status_code,
            endpoint=endpoint,
        )

    def _ssh_argv(self, arguments: tuple[str, ...]) -> tuple[str, ...]:
        if self._ssh_target is None or self._known_hosts_file is None:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNSUPPORTED,
                message="LM Studio control channel is not configured",
                detail={},
            )
        try:
            validate_known_hosts(self._known_hosts_file)
        except ValueError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.INVALID_REQUEST,
                message="known_hosts validation failed",
                detail={},
            ) from exc
        executable = "lms" if self._platform is LmsPlatform.MACOS else "lms.exe"
        return (
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            f"UserKnownHostsFile={self._known_hosts_file}",
            "-o",
            "GlobalKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=7",
            "-o",
            "ServerAliveInterval=5",
            "-o",
            "ServerAliveCountMax=2",
            "--",
            self._ssh_target,
            executable,
            *arguments,
        )

    def _local_control_argv(self, arguments: tuple[str, ...]) -> tuple[str, ...]:
        """**本机控制**：`lms` 直接跑在 omlxcd 所在的机器上（**不经 SSH**）。

        ⚠⚠⚠ **为什么需要它**（§5.69 实测）：
        适配器原本只有**一条**控制通道 —— SSH ⇒
        **「LM Studio 就跑在本机」这件事反而没法控制**（要为本机开一条 SSH 通道 ⇒ 访问控制红线）。
        ⇒ 而 `composition.py` 的既有约定**已经写着「loopback ⇒ 不用 SSH」**
        ⇒ ⇒ **缺的正是这一个本地模式**，不是缺一条 SSH 通道。

        ⚠⚠⚠ **同一性校验是硬前提**：`lms` CLI 控制的是**本机默认那个 LM Studio 实例**，
        而后端指向的 `base_url` **可能**是另一个实例 ⇒
        ⇒ **控制命令会打到错的实例上** ⇒ **加载/卸载错模型**。
        ⇒ ⇒ 每次控制前必须先 `lms server status` **核对端口**（见 `_verify_local_instance`），
        **对不上就 fail-closed**（宁可没有控制通道，也不要控制错实例）。
        """
        if self._lms_executable is None:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNSUPPORTED,
                message="LM Studio local control channel is not configured",
                detail={},
            )
        return (self._lms_executable, *arguments)

    def _control_argv(self, arguments: tuple[str, ...]) -> tuple[str, ...]:
        """**控制命令的 argv** —— 本机直跑 还是 走 SSH，由部署形态决定。"""
        if self._local_control:
            return self._local_control_argv(arguments)
        return self._ssh_argv(arguments)

    def _has_control_channel(self) -> bool:
        """**有没有可用的控制通道** —— SSH 或 本机直跑。

        ⚠ §5.69：**没有控制通道** ⇒ 加载路径只能「放行」（让 LM Studio 自己 JIT）
        ⇒ 那正是 §5.67 记录的**内存洞**（按全局 defaultContextLength 打穿内存）。
        """
        return self._ssh_target is not None or self._local_control

    async def _verify_local_instance(self) -> None:
        """**核对 `lms` CLI 控制的实例 == 后端 `base_url` 指向的实例**（fail-closed）。

        ⚠ **判据从实物推导**：`lms server status` 报的是**本机默认实例的端口**
        （实测 MBP：「The server is running on port 1234.」）⇒
        **端口一致 ⇒ 同一个实例**；**不一致 / 读不出来 ⇒ 不许控制**。
        """
        assert self._lms_executable is not None
        try:
            output = await self._runner((self._lms_executable, "server", "status"), 15.0)
        except asyncio.CancelledError:
            raise
        except AdapterFailure:
            raise
        except (TimeoutError, OSError):
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNSUPPORTED,
                message="LM Studio local instance identity is unverifiable",
                detail={},
            ) from None
        # ⚠⚠⚠ **必须同时读 stdout 与 stderr**（§5.69 实测踩到）：
        # `lms ps --json` / `lms ls --json` 写 **stdout**，
        # 而 `lms server status` 这条**人话状态**写的是 **stderr** ⇒
        # 只读 stdout ⇒ **永远解析不出端口** ⇒ fail-closed ⇒
        # **所有落点变不可用**（实测：装上本地控制后 8 条 lm_studio 落点全变 unavailable）。
        text = (output.stdout or "") + (output.stderr or "")
        match = re.search(r"port\s+(\d+)", text)
        if match is None:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNSUPPORTED,
                message="LM Studio local instance identity is unverifiable",
                detail={},
            )
        if int(match.group(1)) != self._base_port:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNSUPPORTED,
                message="LM Studio local instance does not match the backend base_url",
                detail={},
            )

    async def _run_control(self, arguments: tuple[str, ...], *, timeout: float) -> ProcessOutput:
        argv = self._control_argv(arguments)
        if self._local_control:
            # ⚠⚠⚠ **控制前必须核对「同一个实例」** —— `lms` CLI 控制的是本机默认实例,
            # 而 base_url 可能指向另一个 ⇒ 控制错实例 = 加载/卸载错模型。
            await self._verify_local_instance()
        if self._control_authorizer is not None:
            assert self._ssh_target is not None
            try:
                await self._control_authorizer(self._ssh_target)
            except asyncio.CancelledError:
                raise
            except Exception:
                raise AdapterFailure.from_detail(
                    code=AdapterErrorCode.INVALID_REQUEST,
                    message="LM Studio control authorization failed",
                    detail={},
                ) from None
        try:
            output = await self._runner(argv, timeout)
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.TIMEOUT,
                message="LM Studio control command timed out",
                detail={},
                retryable=True,
            ) from exc
        except ProcessOutputLimitError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.OUTPUT_LIMIT,
                message="LM Studio control output exceeded its safety limit",
                detail={},
            ) from exc
        except ProcessSpawnError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.UNREACHABLE,
                message="LM Studio control process is unavailable",
                detail={},
                retryable=True,
            ) from exc
        except Exception as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio control runner failed",
                detail={},
                retryable=True,
            ) from exc
        if output.returncode != 0:
            remote_detail = f"{output.stderr}\n{output.stdout}".lower()
            unsupported = any(
                marker in remote_detail
                for marker in ("unknown command", "unknown option", "not recognized", "unsupported")
            )
            raise AdapterFailure.from_detail(
                code=(AdapterErrorCode.UNSUPPORTED if unsupported else AdapterErrorCode.BAD_RESPONSE),
                message=(
                    "LM Studio CLI version does not support this command"
                    if unsupported
                    else "LM Studio control command failed"
                ),
                detail={},
                retryable=not unsupported,
            )
        if not output.stdout.strip():
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio control command returned empty output",
                detail={},
            )
        return output

    async def _probe_rest_state(self) -> tuple[tuple[_ControlRow, ...] | None, AdapterError | None]:
        """No SSH control channel: read load state from LM Studio's native REST API.

        ``GET /api/v1/models`` lists every downloaded model with its ``loaded_instances``.
        Without this, a local LM Studio backend (no ``control_endpoint``) reports every
        model as UNKNOWN, and the planner rejects all of its placements as unavailable,
        including JIT-loadable ones. Any failure keeps the old UNKNOWN behaviour.
        """
        unsupported = AdapterError(
            code=AdapterErrorCode.UNSUPPORTED,
            message="LM Studio control channel is not configured",
        )
        try:
            response = await self._send("GET", "/api/v1/models")
            if not response.is_success:
                return None, unsupported
            document = _mapping(cast(object, response.json()))
        except asyncio.CancelledError:
            raise
        except Exception:
            return None, unsupported
        raw_models = _list(document.get("models")) if document is not None else None
        if raw_models is None:
            return None, unsupported
        rows: list[_ControlRow] = []
        for raw in raw_models:
            item = _mapping(raw)
            if item is None:
                continue
            key = item.get("key")
            if not isinstance(key, str):
                continue
            for raw_instance in _list(item.get("loaded_instances")) or []:
                instance = _mapping(raw_instance)
                if instance is None:
                    continue
                identifier = instance.get("id")
                if not isinstance(identifier, str):
                    continue
                config = _mapping(instance.get("config"))
                context = config.get("context_length") if config is not None else None
                ttl = instance.get("remaining_ttl_seconds")
                rows.append(
                    _ControlRow(
                        model_id=key,
                        identifier=identifier,
                        context_length=context if isinstance(context, int) else None,
                        parallel=None,
                        ttl_seconds=ttl if isinstance(ttl, int) else None,
                    )
                )
        return tuple(rows), None

    async def _native_model_ids(self) -> tuple[str, ...]:
        """Every model LM Studio has downloaded, as the ids the routing table uses."""
        ids, _ = await self._native_inventory()
        return ids

    async def _native_inventory(self) -> tuple[tuple[str, ...], dict[str, int]]:
        """LM Studio 原生面：已下载模型的 id 与**物理上下文上限**。

        ``GET /api/v1/models`` is LM Studio's native surface: it lists every
        downloaded model, and each entry's ``key`` is the identifier the routing
        table references (``google/gemma-4-e2b``, ``qwen/qwen3-coder-next``, ...).
        The OpenAI-compatible ``GET /v1/models`` lists only what is loaded, so on an
        idle LM Studio it is empty and the backend looks model-less.

        ⚠⚠⚠ **两个面的键名不一样**（§5.70 实测, 2026-10-24 08:12 · MBP）：

        - REST 原生面 ``/api/v1/models`` ⇒ ``max_context_length``（**snake_case**）
        - CLI ``lms ls --json`` / ``lms ps --json`` ⇒ ``maxContextLength``（**camelCase**）

        ⇒ **读错键名会得到「96 个模型全是 null」的假象** ⇒ 两种拼法都收。
        （⚠ 这不是"防御性编程"，是**实测踩过的坑**：先按 camelCase 读了 REST
        面，得出"原生面没有上下文信息"的错误结论。）

        Returns ``((), {})`` when the native surface is unavailable or unreadable;
        the caller then keeps the previous (empty inventory) behaviour rather than
        failing.
        """
        try:
            response = await self._send("GET", "/api/v1/models")
            if not response.is_success:
                return (), {}
            document = _mapping(cast(object, response.json()))
        except asyncio.CancelledError:
            raise
        except Exception:
            return (), {}
        raw_models = _list(document.get("models")) if document is not None else None
        if raw_models is None:
            return (), {}
        ids: list[str] = []
        contexts: dict[str, int] = {}
        for raw in raw_models:
            item = _mapping(raw)
            if item is None:
                continue
            key = item.get("key")
            if not isinstance(key, str) or not key:
                continue
            try:
                validate_model_token(key)
            except ValueError:
                continue
            if key not in ids:
                ids.append(key)
            context_length = _positive_int(item.get("max_context_length"))
            if context_length is None:
                context_length = _positive_int(item.get("maxContextLength"))
            if context_length is not None:
                contexts[key] = context_length
        return tuple(ids), contexts

    async def _probe_control(self) -> tuple[tuple[_ControlRow, ...] | None, AdapterError | None]:
        if not self._has_control_channel():
            return await self._probe_rest_state()
        try:
            output = await self._run_control(("ps", "--json"), timeout=15.0)
            parsed = cast(object, json.loads(output.stdout))
        except asyncio.CancelledError:
            raise
        except AdapterFailure as failure:
            return None, failure.error
        except (json.JSONDecodeError, UnicodeDecodeError):
            return (
                None,
                AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio control inventory is not valid JSON",
                ),
            )
        raw_rows = _list(parsed)
        if raw_rows is None:
            wrapper = _mapping(parsed)
            wrapper_key: str | None = None
            if wrapper is not None:
                wrapper_keys = frozenset(wrapper.keys())
                if wrapper_keys == frozenset({"models"}):
                    wrapper_key = "models"
                elif wrapper_keys == frozenset({"data"}):
                    wrapper_key = "data"
            if wrapper is not None and wrapper_key is not None:
                raw_rows = _list(wrapper[wrapper_key])
        if raw_rows is None:
            return (
                None,
                AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio control inventory has an invalid JSON shape",
                ),
            )
        rows: list[_ControlRow] = []
        identity_owners: dict[str, int] = {}
        for raw in raw_rows:
            item = _mapping(raw)
            if item is None:
                return (
                    None,
                    AdapterError(
                        code=AdapterErrorCode.BAD_RESPONSE,
                        message="LM Studio control inventory contains an invalid item",
                    ),
                )
            raw_model = item.get("modelKey")
            raw_identifier = item.get("identifier")
            model_id = raw_model if isinstance(raw_model, str) else raw_identifier
            identifier = raw_identifier if isinstance(raw_identifier, str) else model_id
            if not isinstance(model_id, str) or not isinstance(identifier, str):
                return (
                    None,
                    AdapterError(
                        code=AdapterErrorCode.BAD_RESPONSE,
                        message="LM Studio control inventory omits model identity",
                    ),
                )
            try:
                validate_model_token(model_id)
                validate_model_token(identifier, label="identifier")
            except ValueError:
                return (
                    None,
                    AdapterError(
                        code=AdapterErrorCode.BAD_RESPONSE,
                        message="LM Studio control inventory contains an unsafe identity",
                    ),
                )
            identities = {model_id, identifier}
            if any(identity in identity_owners for identity in identities):
                return (
                    None,
                    AdapterError(
                        code=AdapterErrorCode.BAD_RESPONSE,
                        message="LM Studio control inventory contains ambiguous identities",
                    ),
                )
            for identity in identities:
                identity_owners[identity] = len(rows)
            context_length = item.get("contextLength")
            parallel = item.get("parallel")
            ttl_ms = item.get("ttlMs")
            rows.append(
                _ControlRow(
                    model_id=model_id,
                    identifier=identifier,
                    context_length=(
                        context_length
                        if isinstance(context_length, int)
                        and not isinstance(context_length, bool)
                        and context_length > 0
                        else None
                    ),
                    parallel=(
                        parallel
                        if isinstance(parallel, int) and not isinstance(parallel, bool) and parallel > 0
                        else None
                    ),
                    ttl_seconds=(
                        int(ttl_ms / 1000)
                        if isinstance(ttl_ms, (int, float)) and not isinstance(ttl_ms, bool) and ttl_ms > 0
                        else None
                    ),
                )
            )
        return tuple(rows), None

    async def discover(self) -> CapabilitySnapshot:
        observed_at = self._clock()
        try:
            models, control_error, control_known, _ = await self._list_models_with_control()
        except AdapterFailure as failure:
            return CapabilitySnapshot(
                backend_id=self._backend_id,
                reachable=failure.error.code is not AdapterErrorCode.UNREACHABLE,
                compatible=False,
                model_available=False,
                generation_ready=False,
                observed_at=observed_at,
                errors=(failure.error,),
            )

        model_available = bool(models)
        errors = () if control_error is None else (control_error,)
        if self._probe_model_ids is not None:
            probe_id = next((model.id for model in models if model.loaded and model.id in self._probe_model_ids), None)
        else:
            probe_id = next((model.id for model in models if model.loaded is True), None)
        loaded_ids = {model.id for model in models if model.loaded is True}
        # 仅在控制通道可用(loaded 状态确定)时刷新缓存, 失败时保留上一轮快照
        # —— 静默清空会让所有 chat 都走一遍 SSH 加载。
        if control_error is None:
            self._known_loaded_ids = frozenset(loaded_ids)
            self._loaded_cache_valid = True
        generation_ready = False
        if not self._generation_probe:
            # readiness_probe="state"(配置默认): 可用性只看运行时原生状态接口(LM Studio
            # /api/v1/models、Ollama /api/ps、oMLX /v1/models/status), 能否生成交给真实流量的
            # placement 熔断器判定。合成推理探活会: 刷新 TTL 钉住模型; 思考型模型(Splash)在
            # token 预算内正文为空被误判; 模型忙时排队超时被误判 —— 并把后端上所有已加载模型一起判死。
            # 2026-10-24: 必须同时要求 model_available —— CapabilitySnapshot 的校验器规定
            # "generation_ready requires reachability, compatibility, and a model"。
            # 无条件写 True 会让「库存为空」(LM Studio 空闲时 /v1/models 是空数组)直接抛
            # ValidationError → probe 抛 → _fail_stale → 整个后端级 stale → 该后端所有落点全灭,
            # 而且每 45 秒抛一次(实测 2026-10-05 起 3223 次)。这里要求有模型才谈得上「能生成」。
            generation_ready = model_available
        elif probe_id is not None and probe_id in loaded_ids:
            # probe 用独立短超时: 探针模型可能正忙于长生成 (用户真实请求),
            # probe chat 会排在它后面。没有独立超时时, 排队会吃光 backend 级
            # probe_timeout → 整个 discover 被掐死 → 全部 placement 判死
            # (2026-08-22 实测可用性在 30/37↔0/15 摆动)。独立超时后, busy
            # 只损失 generation_ready (该模型自己的 placement 降级), 目录与
            # 加载状态照常返回。
            try:
                async with asyncio.timeout(_PROBE_CHAT_TIMEOUT):
                    probe = await self.chat(
                        ChatRequest(
                            request_id="lmstudio-readiness-probe",
                            model=probe_id,
                            messages=(ChatMessage(role="user", content="Reply O only"),),
                            # 100 而非 1: 输出 reasoning_content 的模型会先消耗思维链 token,
                            # 预算为 1 时 content 必为空 → generation_ready 永假 (后端实际健康
                            # 却被判定不可用)。100 足够覆盖常见思维链前缀并拿到首个可见 token。
                            max_tokens=100,
                            temperature=0.0,
                        )
                    )
            except TimeoutError:
                probe = None
            if probe is not None:
                generation_ready = probe.success and bool(probe.content)
                if probe.error is not None:
                    errors += (probe.error,)
        capabilities = {
            AdapterCapability.CHAT,
            AdapterCapability.STREAMING,
            AdapterCapability.VISION,
        }
        if control_known:
            capabilities.add(AdapterCapability.MODEL_LIFECYCLE)
            capabilities.add(AdapterCapability.TUNING)
        return CapabilitySnapshot(
            backend_id=self._backend_id,
            reachable=True,
            compatible=True,
            model_available=model_available,
            generation_ready=generation_ready,
            observed_at=observed_at,
            protocol_version="openai-compatible-v1",
            capabilities=frozenset(capabilities),
            errors=errors,
        )

    async def list_models(self) -> tuple[ModelRuntime, ...]:
        models, _, _, _ = await self._list_models_with_control()
        return models

    async def _list_models_with_control(
        self,
    ) -> tuple[
        tuple[ModelRuntime, ...],
        AdapterError | None,
        bool,
        Mapping[str, _ControlRow],
    ]:
        endpoint = "/v1/models"
        response = await self._send("GET", endpoint)
        if not response.is_success:
            raise self._http_error(response, endpoint=endpoint)
        document = self._json_object(response, endpoint=endpoint)
        raw_inventory = _list(document.get("data"))
        if raw_inventory is None:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.INCOMPATIBLE,
                message="LM Studio model inventory is incompatible",
                detail={},
                endpoint=endpoint,
            )
        http_ids: list[str] = []
        for raw in raw_inventory:
            item = _mapping(raw)
            model_id = item.get("id") if item is not None else None
            if not isinstance(model_id, str):
                continue
            try:
                validate_model_token(model_id)
            except ValueError:
                continue
            if model_id not in http_ids:
                http_ids.append(model_id)
        # 2026-10-24: /v1/models 是 LM Studio 的 OpenAI 兼容面, 它只列「当前已加载」的模型;
        # LM Studio 空闲时它是空数组 ⇒ 整个后端看起来一个模型都没有(实测 MBP: 磁盘上 96 个
        # 已下载模型, /v1/models 的 data 是 [])。原生面 /api/v1/models 列的是「全部已下载」,
        # 它的 key 就是路由表用的那个 id(例如 google/gemma-4-e2b)⇒ 让「已下载但未加载」的模型
        # (JIT 可加载)不再凭空消失。
        #
        # ⚠⚠⚠ **必须是并集, 不能是「空才兜底」**（§5.69 实测踩到）：
        # 「只列已加载」这个面**一旦非空**（实测: 加载了 minicpm-v-4.6 之后它就只列那 1 个）
        # ⇒ **其余 7 个已下载模型会从库存里整体消失** ⇒ **它们的落点全部变 unavailable**
        # ⇒ **后端级 stale 的另一种形态**：后端是 fresh 的, 但库存少了一大截。
        # ⇒ ⇒ 原生面是**完整清单** ⇒ **恒取并集**。
        native_ids, native_contexts = await self._native_inventory()
        for native_id in native_ids:
            if native_id not in http_ids:
                http_ids.append(native_id)
        # ⚠⚠⚠ **实物真值入库**（§5.70）：原生面的 `max_context_length` 是
        # **模型的物理上限** ⇒ 声明超过它时按它算（fail-closed）。
        # ⚠ 原生面这一轮读不到时**保留上一轮的已知值** ⇒ 不因为一次抖动
        #   把「已知物理上限」降级成「不知道」。
        if native_contexts:
            self._native_contexts.update(native_contexts)

        control_rows, control_error = await self._probe_control()
        control_by_model: dict[str, _ControlRow] = {}
        control_only_ids: list[str] = []
        if control_rows is not None:
            for row in control_rows:
                matched_ids = [http_id for http_id in http_ids if http_id in {row.model_id, row.identifier}]
                if len(matched_ids) > 1:
                    control_rows = None
                    control_error = AdapterError(
                        code=AdapterErrorCode.BAD_RESPONSE,
                        message="LM Studio HTTP and control identities are ambiguous",
                    )
                    control_by_model.clear()
                    control_only_ids.clear()
                    break
                matched_id = matched_ids[0] if matched_ids else None
                if matched_id is not None:
                    control_by_model[matched_id] = row
                else:
                    control_by_model[row.model_id] = row
                    control_only_ids.append(row.model_id)
        all_ids = list(http_ids)
        all_ids.extend(model_id for model_id in control_only_ids if model_id not in all_ids)
        models = tuple(
            ModelRuntime(
                id=model_id,
                state=(
                    ModelRuntimeState.UNKNOWN
                    if control_rows is None
                    else ModelRuntimeState.LOADED
                    if model_id in control_by_model
                    else ModelRuntimeState.AVAILABLE
                ),
                loaded=(None if control_rows is None else model_id in control_by_model),
                context_limit=(control_by_model[model_id].context_length if model_id in control_by_model else None),
            )
            for model_id in all_ids
        )
        return models, control_error, control_rows is not None, control_by_model

    async def load_model(self, model_id: str, *, idempotency_key: str | None = None) -> LifecycleResult:
        return await self._change_model_state(
            model_id,
            load=True,
            idempotency_key=idempotency_key,
            options=self._load_options,
        )

    async def unload_model(self, model_id: str, *, idempotency_key: str | None = None) -> LifecycleResult:
        return await self._change_model_state(
            model_id,
            load=False,
            idempotency_key=idempotency_key,
            options=self._load_options,
        )

    @staticmethod
    def _lifecycle_failure(
        model_id: str,
        error: AdapterError,
        *,
        idempotency_key: str | None,
    ) -> LifecycleResult:
        return LifecycleResult(
            model_id=model_id,
            status=(
                OperationStatus.UNSUPPORTED if error.code is AdapterErrorCode.UNSUPPORTED else OperationStatus.FAILED
            ),
            changed=False,
            idempotency_key=idempotency_key,
            error=error,
        )

    async def _change_model_state(
        self,
        model_id: str,
        *,
        load: bool,
        idempotency_key: str | None,
        options: LmsLoadOptions,
    ) -> LifecycleResult:
        if not self._local_control:
            return await self._change_model_state_locked(
                model_id,
                load=load,
                idempotency_key=idempotency_key,
                options=options,
            )
        try:
            async with _local_load_lock():
                return await self._change_model_state_locked(
                    model_id,
                    load=load,
                    idempotency_key=idempotency_key,
                    options=options,
                )
        except (TimeoutError, RuntimeError) as error:
            return self._lifecycle_failure(
                model_id,
                AdapterError(
                    code=AdapterErrorCode.TIMEOUT if isinstance(error, TimeoutError) else AdapterErrorCode.UNSUPPORTED,
                    message=f"local LM Studio load lock unavailable: {error}",
                    retryable=True,
                ),
                idempotency_key=idempotency_key,
            )

    async def _change_model_state_locked(
        self,
        model_id: str,
        *,
        load: bool,
        idempotency_key: str | None,
        options: LmsLoadOptions,
    ) -> LifecycleResult:
        try:
            validate_model_token(model_id)
        except ValueError:
            return self._lifecycle_failure(
                model_id,
                AdapterError(
                    code=AdapterErrorCode.INVALID_REQUEST,
                    message="model is not a safe lms argument",
                ),
                idempotency_key=idempotency_key,
            )
        try:
            models, control_error, _, control_by_model = await self._list_models_with_control()
        except AdapterFailure as failure:
            return self._lifecycle_failure(model_id, failure.error, idempotency_key=idempotency_key)
        model = next((candidate for candidate in models if candidate.id == model_id), None)
        if model is None:
            return self._lifecycle_failure(
                model_id,
                AdapterError(
                    code=AdapterErrorCode.MODEL_UNAVAILABLE,
                    message="model is not present in the LM Studio inventory",
                ),
                idempotency_key=idempotency_key,
            )
        if model.loaded is None:
            return LifecycleResult(
                model_id=model_id,
                status=OperationStatus.FAILED,
                changed=False,
                idempotency_key=idempotency_key,
                error=control_error
                or AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="model loaded state is indeterminate",
                    retryable=True,
                ),
            )
        if model.loaded is load:
            return LifecycleResult(
                model_id=model_id,
                status=OperationStatus.UNCHANGED,
                changed=False,
                idempotency_key=idempotency_key,
            )

        if load:
            # ⚠⚠⚠ **逐模型算上下文**（§5.70）：`-c` 必须**永远有值**。
            # 旧实现是「后端级 min(各落点声明, default=None)」⇒ 没人声明就
            # **不带 -c** ⇒ LM Studio 回落到全局 defaultContextLength
            # （实测 262144）⇒ **路由承诺 32768、实到 262144** ⇒
            # 28GB+ 权重按最大上下文分配，直接打穿统一内存（2026-08-22 实测）。
            arguments = self._load_arguments(
                model_id,
                options.model_copy(update={"context_length": self._effective_load_context(model_id)}),
            )
        else:
            arguments = ("unload", control_by_model[model_id].identifier)
        try:
            await self._run_control(arguments, timeout=300.0)
            verified, verify_error, _, _ = await self._list_models_with_control()
        except AdapterFailure as failure:
            return self._lifecycle_failure(model_id, failure.error, idempotency_key=idempotency_key)
        verified_model = next((candidate for candidate in verified if candidate.id == model_id), None)
        if verified_model is None or verified_model.loaded is None or verified_model.loaded is not load:
            return self._lifecycle_failure(
                model_id,
                verify_error
                or AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio lifecycle postcondition did not verify",
                    retryable=True,
                ),
                idempotency_key=idempotency_key,
            )
        return LifecycleResult(
            model_id=model_id,
            status=OperationStatus.SUCCEEDED,
            changed=True,
            idempotency_key=idempotency_key,
        )

    def _effective_load_context(self, model_id: str) -> int:
        """这个模型**实际以多少上下文加载**（§5.70）。

        规则见 :func:`omlxc.domain.context.effective_context_limit`：

        - ``声明``（``placement.context_limit``）只能**收紧**；
        - ``实物``（原生面 ``max_context_length``）是**硬上限**；
        - 谁都没说 ⇒ 回落 **32768**（既有口径，catalog 侧同一个兜底）。

        ⚠⚠⚠ **绝不能返回 None**：返回 None 等于「不带 ``-c``」
        ⇒ LM Studio 按全局默认加载 ⇒ 实测 262144 ⇒ 内存打穿。
        ⇒ **这条分支必须 fail-closed。**

        ⚠ ``load_options.context_length`` 仍然作为**上限**生效
        （直接构造适配器的调用方可以用它压住所有模型）⇒ 只能更严，不能更松。
        """
        context_length = effective_context_limit(
            self._placement_context_limits.get(model_id),
            self._native_contexts.get(model_id),
        )
        ceiling = self._load_options.context_length
        if ceiling is not None:
            context_length = min(context_length, ceiling)
        return context_length

    @staticmethod
    def _load_arguments(model_id: str, options: LmsLoadOptions) -> tuple[str, ...]:
        arguments = ["load", model_id]
        if options.context_length is not None:
            arguments.extend(("-c", str(options.context_length)))
        if options.parallel is not None:
            arguments.extend(("--parallel", str(options.parallel)))
        else:
            # Never inherit LM Studio's global parallel default for an automatic load.
            arguments.extend(("--parallel", "1"))
        if options.ttl_seconds is not None:
            arguments.extend(("--ttl", str(options.ttl_seconds)))
        arguments.extend(("--identifier", options.identifier or stable_instance_identifier(model_id)))
        if options.yes:
            arguments.append("-y")
        return tuple(arguments)

    async def tune(self, request: TuneRequest) -> TuneResult:
        if request.scope is not TuneScope.MODEL or request.model_id is None:
            return self._tune_failure(
                request,
                AdapterError(
                    code=AdapterErrorCode.UNSUPPORTED,
                    message="LM Studio supports only model-scoped CLI tuning",
                ),
            )
        raw_settings = request.settings.model_dump(exclude_unset=True)
        supported = {"max_context_window", "ttl_seconds"}
        if not raw_settings or set(raw_settings) - supported:
            return self._tune_failure(
                request,
                AdapterError(
                    code=AdapterErrorCode.UNSUPPORTED,
                    message="LM Studio cannot map the requested tuning fields safely",
                ),
            )
        model_id = request.model_id
        try:
            validate_model_token(model_id)
            (
                models,
                state_error,
                control_known,
                control_by_model,
            ) = await self._list_models_with_control()
        except ValueError:
            return self._tune_failure(
                request,
                AdapterError(
                    code=AdapterErrorCode.INVALID_REQUEST,
                    message="model is not a safe lms argument",
                ),
            )
        except AdapterFailure as failure:
            return self._tune_failure(request, failure.error)
        model = next((candidate for candidate in models if candidate.id == model_id), None)
        if not control_known or (model is not None and model.loaded is None):
            return self._tune_failure(
                request,
                state_error
                or AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio tuning state is indeterminate",
                ),
            )
        row = control_by_model.get(model_id)
        if model is None or model.loaded is not True or row is None:
            return self._tune_failure(
                request,
                AdapterError(
                    code=AdapterErrorCode.UNSUPPORTED,
                    message="LM Studio tuning requires a confirmed loaded model",
                ),
            )
        desired_context = cast(int | None, raw_settings.get("max_context_window"))
        desired_ttl = cast(int | None, raw_settings.get("ttl_seconds"))
        changed_fields = tuple(
            field
            for field, actual, desired in (
                ("max_context_window", row.context_length, desired_context),
                ("ttl_seconds", row.ttl_seconds, desired_ttl),
            )
            if desired is not None and actual != desired
        )
        if not changed_fields:
            return TuneResult(
                scope=request.scope,
                model_id=model_id,
                status=OperationStatus.UNCHANGED,
                idempotency_key=request.idempotency_key,
            )
        if row.parallel is None:
            return self._tune_failure(
                request,
                AdapterError(
                    code=AdapterErrorCode.UNSUPPORTED,
                    message="LM Studio tuning cannot preserve an unknown parallel setting",
                ),
            )
        options = LmsLoadOptions(
            context_length=desired_context or row.context_length,
            parallel=row.parallel,
            ttl_seconds=desired_ttl or row.ttl_seconds,
            identifier=row.identifier,
        )
        unload_verified = False
        try:
            await self._run_control(("unload", row.identifier), timeout=300.0)
            (
                unloaded_models,
                unloaded_error,
                unloaded_control_known,
                unloaded_by_model,
            ) = await self._list_models_with_control()
            unloaded_model = next((candidate for candidate in unloaded_models if candidate.id == model_id), None)
            if (
                not unloaded_control_known
                or unloaded_model is None
                or unloaded_model.loaded is not False
                or model_id in unloaded_by_model
            ):
                return self._tune_failure(
                    request,
                    unloaded_error
                    or AdapterError(
                        code=AdapterErrorCode.BAD_RESPONSE,
                        message="LM Studio tune unload postcondition did not verify",
                        retryable=True,
                    ),
                )
            unload_verified = True
            await self._run_control(self._load_arguments(row.model_id, options), timeout=300.0)
            (
                loaded_models,
                loaded_error,
                loaded_control_known,
                loaded_by_model,
            ) = await self._list_models_with_control()
        except AdapterFailure as failure:
            if unload_verified:
                return self._tune_failure(
                    request,
                    AdapterError(
                        code=AdapterErrorCode.PARTIAL_FAILURE,
                        message=(
                            "LM Studio tuning partially applied: the original model was "
                            "unloaded but the replacement load failed"
                        ),
                    ),
                )
            return self._tune_failure(request, failure.error)
        loaded_model = next((candidate for candidate in loaded_models if candidate.id == model_id), None)
        verified = loaded_by_model.get(model_id)
        if (
            not loaded_control_known
            or loaded_model is None
            or loaded_model.loaded is not True
            or verified is None
            or verified.context_length != options.context_length
            or verified.parallel != options.parallel
            or verified.ttl_seconds != options.ttl_seconds
        ):
            return self._tune_failure(
                request,
                AdapterError(
                    code=AdapterErrorCode.PARTIAL_FAILURE,
                    message=(
                        "LM Studio tuning partially applied: the original model was "
                        "unloaded but the replacement load did not verify"
                    ),
                    retryable=loaded_error.retryable if loaded_error is not None else True,
                ),
            )
        return TuneResult(
            scope=request.scope,
            model_id=model_id,
            status=OperationStatus.SUCCEEDED,
            changed_fields=changed_fields,
            idempotency_key=request.idempotency_key,
        )

    @staticmethod
    def _tune_failure(request: TuneRequest, error: AdapterError) -> TuneResult:
        return TuneResult(
            scope=request.scope,
            model_id=request.model_id,
            status=(
                OperationStatus.UNSUPPORTED if error.code is AdapterErrorCode.UNSUPPORTED else OperationStatus.FAILED
            ),
            idempotency_key=request.idempotency_key,
            error=error,
        )

    @staticmethod
    def _message_payload(message: ChatMessage) -> dict[str, object]:
        return cast(dict[str, object], message.model_dump(mode="json"))

    def _chat_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, object]:
        # LM Studio has no stable cross-version wire knob for thinking-off.  Send only
        # OpenAI-compatible fields, then fail closed while filtering response reasoning.
        # 2026-11-05: temperature 仅在显式设置时下发 —— 默认 0.0 会让 thinking 模型
        # (qwythos-1m)的思考链吃光 max_tokens, content 恒空 → "no visible content" 503。
        payload: dict[str, object] = {
            "model": request.model,
            "messages": [self._message_payload(message) for message in request.messages],
            "max_tokens": request.max_tokens,
            "stream": stream,
            **tools_payload(request),
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    async def _ensure_loaded_before_http(self, model_id: str) -> AdapterError | None:
        """未加载的模型禁止裸 HTTP 直发 — 那会触发 LM Studio JIT 按全局
        defaultContextLength (本机为 "max") 失控加载。先走 SSH 受控
        lms load (幂等, 带 -c), 成功后更新缓存放行。"""
        # 缓存无效 = 尚未跑过 discover (daemon 冷启动/首轮探测前), 无信息
        # 不拦截, 保留既有行为。
        if not self._loaded_cache_valid or model_id in self._known_loaded_ids:
            return None
        if not self._has_control_channel():
            # 无控制通道时无从受控加载; 放行是既有行为 (JIT 风险由 LM Studio
            # 全局设置兜底), 不在本修复范围内改变无控制通道后端的语义。
            # ⚠⚠⚠ §5.69: **本机 LM Studio 现在有本地控制通道了** ⇒ 不再走这条放行路径。
            return None
        result = await self.load_model(model_id)
        if result.status in (OperationStatus.SUCCEEDED, OperationStatus.UNCHANGED):
            self._known_loaded_ids = self._known_loaded_ids | {model_id}
            return None
        return result.error or AdapterError(
            code=AdapterErrorCode.MODEL_UNAVAILABLE,
            message="LM Studio guarded load before chat failed",
        )

    async def chat(self, request: ChatRequest) -> ChatResult:
        guard_failure = await self._ensure_loaded_before_http(request.model)
        if guard_failure is not None:
            return ChatResult(request_id=request.request_id, success=False, error=guard_failure)
        endpoint = "/v1/chat/completions"
        try:
            response = await self._send("POST", endpoint, payload=self._chat_payload(request, stream=False))
            if not response.is_success:
                raise self._http_error(response, endpoint=endpoint)
            document = self._json_object(response, endpoint=endpoint)
            content, tool_calls, finish_reason = self._parse_chat_choice(document)
            safe_content, unclosed = self._strip_reasoning(content)
            if unclosed:
                raise AdapterFailure.from_detail(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio chat response contains an unclosed reasoning block",
                    detail={},
                )
            if not safe_content and not tool_calls:
                raise AdapterFailure.from_detail(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio chat response contains no visible content",
                    detail={},
                )
        except AdapterFailure as failure:
            return ChatResult(
                request_id=request.request_id,
                success=False,
                error=failure.error,
            )
        return ChatResult(
            request_id=request.request_id,
            success=True,
            content=safe_content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=self._parse_usage(document.get("usage")),
        )

    @staticmethod
    def _parse_chat_choice(
        document: Mapping[str, object],
    ) -> tuple[str, tuple[ChatToolCall, ...], str | None]:
        choices = _list(document.get("choices"))
        choice = _mapping(choices[0]) if choices else None
        message = _mapping(choice.get("message")) if choice is not None else None
        if message is None:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio chat response has no message",
                detail={},
            )
        content = message.get("content")
        try:
            tool_calls = parse_tool_calls(message.get("tool_calls"))
        except ValueError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio chat response contains invalid tool calls",
                detail={},
            ) from exc
        finish_reason = choice.get("finish_reason") if choice is not None else None
        typed_finish = finish_reason if isinstance(finish_reason, str) else None
        if tool_calls and typed_finish in {None, "stop"}:
            typed_finish = "tool_calls"
        return (
            content if isinstance(content, str) else "",
            tool_calls,
            typed_finish,
        )

    @staticmethod
    def _strip_reasoning(content: str) -> tuple[str, bool]:
        filtered = ReasoningFilter()
        safe = filtered.feed(content)
        remaining, unclosed = filtered.finish()
        return safe + remaining, unclosed

    @staticmethod
    def _parse_usage(value: object) -> TokenUsage | None:
        mapping = _mapping(value)
        if mapping is None:
            return None

        def count(key: str) -> int:
            raw = mapping.get(key, 0)
            return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0 else 0

        return TokenUsage(
            prompt_tokens=count("prompt_tokens"),
            completion_tokens=count("completion_tokens"),
            total_tokens=count("total_tokens"),
        )

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        endpoint = "/v1/embeddings"
        try:
            response = await self._send("POST", endpoint, payload={"model": request.model, "input": request.input})
            if not response.is_success:
                raise self._http_error(response, endpoint=endpoint)
            document = self._json_object(response, endpoint=endpoint)
            embeddings = self._parse_embeddings(document)
        except AdapterFailure as failure:
            return EmbeddingResult(
                request_id=request.request_id,
                status=(
                    OperationStatus.UNSUPPORTED
                    if failure.error.code is AdapterErrorCode.UNSUPPORTED
                    else OperationStatus.FAILED
                ),
                error=failure.error,
            )
        return EmbeddingResult(
            request_id=request.request_id,
            status=OperationStatus.SUCCEEDED,
            embeddings=embeddings,
            usage=self._parse_usage(document.get("usage")),
        )

    @staticmethod
    def _parse_embeddings(document: Mapping[str, object]) -> tuple[tuple[float, ...], ...]:
        data = _list(document.get("data"))
        if not data:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio embedding response has no vectors",
                detail={},
            )
        vectors: list[tuple[float, ...]] = []
        for raw in data:
            item = _mapping(raw)
            vector = _list(item.get("embedding")) if item is not None else None
            if vector is None or not all(
                isinstance(number, (int, float)) and not isinstance(number, bool) for number in vector
            ):
                raise AdapterFailure.from_detail(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio embedding vector is invalid",
                    detail={},
                )
            vectors.append(tuple(float(cast(int | float, number)) for number in vector))
        return tuple(vectors)

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        endpoint = "/v1/chat/completions"
        guard_failure = await self._ensure_loaded_before_http(request.model)
        if guard_failure is not None:
            yield self._stream_error(request.request_id, guard_failure, emitted_content=False)
            return
        emitted_content = False
        saw_data = False
        finish_reason: str | None = None
        reasoning_filter = ReasoningFilter()
        decoder = SSEDecoder()
        try:
            async with self._client.stream(
                "POST",
                self._url(endpoint),
                json=self._chat_payload(request, stream=True),
                timeout=self._timeout,
            ) as response:
                if not response.is_success:
                    yield self._stream_error(
                        request.request_id,
                        self._http_error(response, endpoint=endpoint).error,
                        emitted_content=False,
                    )
                    return
                try:
                    async for chunk in response.aiter_bytes():
                        for data in decoder.feed(chunk):
                            saw_data = True
                            events, emitted_content, complete, finish_reason = self._stream_frame_events(
                                request_id=request.request_id,
                                data=data,
                                reasoning_filter=reasoning_filter,
                                emitted_content=emitted_content,
                                finish_reason=finish_reason,
                            )
                            for event in events:
                                yield event
                            if complete:
                                return
                    finish = decoder.finish()
                except UnicodeDecodeError:
                    yield self._stream_error(
                        request.request_id,
                        AdapterError(
                            code=AdapterErrorCode.BAD_RESPONSE,
                            message="LM Studio stream emitted invalid UTF-8",
                        ),
                        emitted_content=emitted_content,
                    )
                    return
                for data in finish.events:
                    saw_data = True
                    events, emitted_content, complete, finish_reason = self._stream_frame_events(
                        request_id=request.request_id,
                        data=data,
                        reasoning_filter=reasoning_filter,
                        emitted_content=emitted_content,
                        finish_reason=finish_reason,
                    )
                    for event in events:
                        yield event
                    if complete:
                        return
                if finish.incomplete_event:
                    yield self._stream_error(
                        request.request_id,
                        AdapterError(
                            code=AdapterErrorCode.BAD_RESPONSE,
                            message="LM Studio stream ended with an incomplete SSE event",
                            retryable=not emitted_content,
                        ),
                        emitted_content=emitted_content,
                    )
                    return
        except httpx.TimeoutException:
            yield self._stream_error(
                request.request_id,
                AdapterError(
                    code=AdapterErrorCode.TIMEOUT,
                    message="LM Studio stream timed out",
                    retryable=not emitted_content,
                ),
                emitted_content=emitted_content,
            )
            return
        except httpx.TransportError:
            yield self._stream_error(
                request.request_id,
                AdapterError(
                    code=AdapterErrorCode.STREAM_INTERRUPTED,
                    message="LM Studio stream was interrupted",
                    retryable=not emitted_content,
                    emitted_content=emitted_content,
                    phase=(StreamPhase.AFTER_CONTENT if emitted_content else StreamPhase.BEFORE_CONTENT),
                ),
                emitted_content=emitted_content,
            )
            return
        yield self._stream_error(
            request.request_id,
            AdapterError(
                code=(AdapterErrorCode.STREAM_INTERRUPTED if saw_data else AdapterErrorCode.BAD_RESPONSE),
                message=(
                    "LM Studio stream ended before completion"
                    if saw_data
                    else "LM Studio stream returned an empty body"
                ),
                retryable=not emitted_content,
                emitted_content=emitted_content,
                phase=(StreamPhase.AFTER_CONTENT if emitted_content else StreamPhase.BEFORE_CONTENT),
            ),
            emitted_content=emitted_content,
        )

    def _stream_frame_events(
        self,
        *,
        request_id: str,
        data: str,
        reasoning_filter: ReasoningFilter,
        emitted_content: bool,
        finish_reason: str | None,
    ) -> tuple[tuple[StreamEvent, ...], bool, bool, str | None]:
        if data.strip() == "[DONE]":
            events: list[StreamEvent] = []
            remaining, unclosed = reasoning_filter.finish()
            if unclosed:
                error = AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio stream ended with an unclosed reasoning block",
                    retryable=not emitted_content,
                )
                return (
                    (self._stream_error(request_id, error, emitted_content=emitted_content),),
                    emitted_content,
                    True,
                    finish_reason,
                )
            if remaining:
                emitted_content = True
                events.append(
                    StreamEvent(
                        kind=StreamEventKind.CONTENT,
                        request_id=request_id,
                        content=remaining,
                        emitted_content=True,
                        phase=StreamPhase.AFTER_CONTENT,
                    )
                )
            if not emitted_content:
                error = AdapterError(
                    code=AdapterErrorCode.BAD_RESPONSE,
                    message="LM Studio stream completed without visible content",
                )
                return (
                    (self._stream_error(request_id, error, emitted_content=False),),
                    False,
                    True,
                    finish_reason,
                )
            events.append(
                StreamEvent(
                    kind=StreamEventKind.DONE,
                    request_id=request_id,
                    finish_reason=finish_reason,
                    emitted_content=emitted_content,
                    phase=StreamPhase.COMPLETE,
                )
            )
            return tuple(events), emitted_content, True, finish_reason
        try:
            parsed = cast(object, json.loads(data))
        except json.JSONDecodeError:
            error = AdapterError(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio stream emitted non-JSON data",
            )
            return (
                (self._stream_error(request_id, error, emitted_content=emitted_content),),
                emitted_content,
                True,
                finish_reason,
            )
        if not isinstance(parsed, dict):
            error = AdapterError(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio stream emitted an unexpected JSON shape",
            )
            return (
                (self._stream_error(request_id, error, emitted_content=emitted_content),),
                emitted_content,
                True,
                finish_reason,
            )
        document = cast(dict[str, object], parsed)
        events: list[StreamEvent] = []
        usage = self._parse_usage(document.get("usage"))
        if usage is not None:
            events.append(
                StreamEvent(
                    kind=StreamEventKind.USAGE,
                    request_id=request_id,
                    usage=usage,
                    emitted_content=emitted_content,
                    phase=(StreamPhase.AFTER_CONTENT if emitted_content else StreamPhase.BEFORE_CONTENT),
                )
            )
        try:
            content, tool_calls, frame_finish_reason = self._parse_stream_choice(document)
        except AdapterFailure as failure:
            return (
                (self._stream_error(request_id, failure.error, emitted_content=emitted_content),),
                emitted_content,
                True,
                finish_reason,
            )
        finish_reason = frame_finish_reason or finish_reason
        if tool_calls:
            emitted_content = True
            events.append(
                StreamEvent(
                    kind=StreamEventKind.TOOL_CALL,
                    request_id=request_id,
                    tool_calls=tool_calls,
                    emitted_content=True,
                    phase=StreamPhase.AFTER_CONTENT,
                )
            )
        content = reasoning_filter.feed(content)
        if content:
            emitted_content = True
            events.append(
                StreamEvent(
                    kind=StreamEventKind.CONTENT,
                    request_id=request_id,
                    content=content,
                    finish_reason=frame_finish_reason,
                    emitted_content=True,
                    phase=StreamPhase.AFTER_CONTENT,
                )
            )
        return tuple(events), emitted_content, False, finish_reason

    @staticmethod
    def _parse_stream_choice(
        document: Mapping[str, object],
    ) -> tuple[str, tuple[ToolCallDelta, ...], str | None]:
        choices = _list(document.get("choices"))
        choice = _mapping(choices[0]) if choices else None
        delta = _mapping(choice.get("delta")) if choice is not None else None
        content = delta.get("content") if delta is not None else ""
        try:
            tool_calls = parse_tool_call_deltas(delta.get("tool_calls") if delta is not None else None)
        except ValueError as exc:
            raise AdapterFailure.from_detail(
                code=AdapterErrorCode.BAD_RESPONSE,
                message="LM Studio stream contains invalid tool call deltas",
                detail={},
            ) from exc
        finish_reason = choice.get("finish_reason") if choice is not None else None
        typed_finish = finish_reason if isinstance(finish_reason, str) else None
        if tool_calls and typed_finish in {None, "stop"}:
            typed_finish = "tool_calls"
        return (
            content if isinstance(content, str) else "",
            tool_calls,
            typed_finish,
        )

    @staticmethod
    def _stream_error(request_id: str, error: AdapterError, *, emitted_content: bool) -> StreamEvent:
        phase = StreamPhase.AFTER_CONTENT if emitted_content else StreamPhase.BEFORE_CONTENT
        normalized = error.model_copy(update={"emitted_content": emitted_content, "phase": phase})
        return StreamEvent(
            kind=StreamEventKind.ERROR,
            request_id=request_id,
            error=normalized,
            emitted_content=emitted_content,
            phase=phase,
        )
