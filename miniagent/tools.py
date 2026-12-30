"""工具注册机制：Tool 定义、参数 Schema 校验、带超时的执行。"""
from __future__ import annotations

import concurrent.futures as cf
import json
from dataclasses import dataclass
from typing import Any, Callable


class ToolError(Exception):
    """工具可预期的失败（参数不合理、业务规则不满足）。消息会原样回给 LLM，让它自己修正。"""


@dataclass
class ToolContext:
    """执行工具时注入的会话信息。state 就是 session.state，工具的会话级数据（如待办）存在这里。"""

    user_id: str
    session_id: str
    state: dict


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema，顶层必须是 object
    func: Callable[[dict, ToolContext], Any]
    idempotent: bool = False  # 幂等的工具超时后才允许框架自动重试
    timeout_s: float = 10.0


@dataclass
class ToolResult:
    ok: bool
    content: str
    attempts: int = 1


# JSON Schema 类型名 -> Python 类型。bool 是 int 的子类，所以 number/integer 要单独排除 bool。
_TYPES = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate(schema: dict, value: Any, path: str = "args") -> list[str]:
    """校验 value 是否符合 schema，返回错误列表（空列表表示通过）。

    只实现工具参数用得到的 JSON Schema 子集：type / enum / properties / required / items。
    返回全部错误而不是遇到第一个就抛，是为了让 LLM 一次改对。
    """
    errors: list[str] = []
    expected = schema.get("type")
    if expected:
        py_type = _TYPES[expected]
        is_bool_as_number = expected in ("number", "integer") and isinstance(value, bool)
        if not isinstance(value, py_type) or is_bool_as_number:
            return [f"{path} 应为 {expected}，实际是 {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} 必须是 {schema['enum']} 之一")
    if expected == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path} 缺少必填参数 {key}")
        for key, sub_value in value.items():
            if key not in props:
                errors.append(f"{path} 含未定义的参数 {key}")
            else:
                errors.extend(validate(props[key], sub_value, f"{path}.{key}"))
    if expected == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate(schema["items"], item, f"{path}[{i}]"))
    return errors


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        # 工具跑在线程池里只为了能设超时；Agent 主循环本身是串行的。
        self._pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具 {tool.name} 已注册")
        if tool.parameters.get("type") != "object":
            raise ValueError(f"工具 {tool.name} 的参数 Schema 顶层必须是 object")
        self._tools[tool.name] = tool

    def tool(self, name: str, description: str, parameters: dict, **options: Any):
        """装饰器形式的注册：@registry.tool("calculator", "...", {...})"""

        def decorator(func: Callable[[dict, ToolContext], Any]):
            self.register(Tool(name, description, parameters, func, **options))
            return func

        return decorator

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        """给 LLM 看的工具清单。按注册顺序输出，保证 system prompt 每次都一样。"""
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        """执行工具。任何失败都收敛成 ToolResult(ok=False)，绝不向主循环抛异常。"""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"未知工具 {name}，可用工具：{self.names()}")
        errors = validate(tool.parameters, args)
        if errors:
            return ToolResult(False, "参数不合法：" + "；".join(errors))

        max_attempts = 2 if tool.idempotent else 1
        for attempt in range(1, max_attempts + 1):
            future = self._pool.submit(tool.func, args, ctx)
            try:
                output = future.result(timeout=tool.timeout_s)
            except cf.TimeoutError:
                # Python 无法杀掉运行中的线程，cancel 只对还没开始的任务有效。
                # 所以超时后副作用可能已经发生：只有声明了 idempotent 的工具才重试。
                future.cancel()
                if attempt < max_attempts:
                    continue
                hint = "" if tool.idempotent else "（该工具非幂等，操作可能已生效，请先确认再决定是否重试）"
                return ToolResult(False, f"工具执行超时（{tool.timeout_s}s）{hint}", attempt)
            except ToolError as e:
                return ToolResult(False, str(e), attempt)
            except Exception as e:  # 工具内部 bug 也不能把 Agent 打挂
                return ToolResult(False, f"工具内部错误 {type(e).__name__}: {e}", attempt)
            if not isinstance(output, str):
                output = json.dumps(output, ensure_ascii=False)
            return ToolResult(True, output, attempt)
        raise AssertionError("unreachable")
