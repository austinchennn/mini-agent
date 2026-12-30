"""内置工具：calculator、search（mock）、weather（mock）、todo。"""
from __future__ import annotations

import ast
import math
import operator

from .tools import ToolContext, ToolError, ToolRegistry

# ---------- calculator：用 AST 白名单求值，绝不 eval ----------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}


def _eval_node(node: ast.AST):
    """只认数字、四则/幂/取模、正负号和少数几个函数；其他节点（名字、属性、下标…）一律拒绝。"""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("指数过大（上限 100）")  # 防止 9**9**9 这类把 CPU/内存打满
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ToolError(f"不支持的表达式成分：{type(node).__name__}")


def calculate(expression: str) -> str:
    if len(expression) > 200:
        raise ToolError("表达式过长（上限 200 字符）")
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree.body)
    except SyntaxError:
        raise ToolError(f"表达式语法错误：{expression}")
    except ZeroDivisionError:
        raise ToolError("除数不能为 0")
    except (OverflowError, ValueError, TypeError) as e:
        raise ToolError(f"计算失败：{e}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # 6.0 显示成 6
    return str(value)


# ---------- search / weather：mock 数据 ----------

_DOCS = [
    {
        "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
        "keywords": ["react", "推理", "agent", "思考"],
        "snippet": "ReAct 让模型交替输出 Thought 和 Action，并把工具的 Observation 回填进上下文，形成循环。",
    },
    {
        "title": "KV Cache 与 Prompt Caching",
        "keywords": ["kv", "cache", "缓存", "prompt caching"],
        "snippet": "自回归模型按前缀复用 KV Cache；上下文前缀越稳定，命中率越高，首 token 延迟和成本越低。",
    },
    {
        "title": "Redis 滑动窗口限流",
        "keywords": ["redis", "限流", "滑动窗口"],
        "snippet": "用 ZSET 存请求时间戳，ZREMRANGEBYSCORE 清理窗口外数据后 ZCARD 计数，整体放进 Lua 保证原子性。",
    },
    {
        "title": "周报写作模板",
        "keywords": ["周报", "模板", "总结"],
        "snippet": "周报三段式：本周完成（带数据）、遇到的问题与风险、下周计划。",
    },
]

_WEATHER = {
    "广州": {"condition": "多云", "temp_c": 22, "humidity": 70},
    "厦门": {"condition": "晴", "temp_c": 20, "humidity": 65},
    "北京": {"condition": "晴", "temp_c": -2, "humidity": 30},
    "上海": {"condition": "小雨", "temp_c": 8, "humidity": 80},
    "多伦多": {"condition": "小雪", "temp_c": -6, "humidity": 75},
}


def search(query: str, top_k: int = 3) -> list[dict] | str:
    """按"命中关键词个数"打分的 mock 检索。真实实现换成搜索 API 即可，接口不变。"""
    q = query.lower()
    scored = [(sum(k in q for k in doc["keywords"]), doc) for doc in _DOCS]
    hits = [doc for score, doc in sorted(scored, key=lambda x: -x[0]) if score > 0]
    if not hits:
        return "没有找到相关结果"  # 没结果不是错误，正常返回让 LLM 决定换词还是如实告知
    return [{"title": d["title"], "snippet": d["snippet"]} for d in hits[:top_k]]


def weather(city: str) -> dict:
    if city not in _WEATHER:
        raise ToolError(f"暂不支持城市 {city}，支持：{list(_WEATHER)}")
    return {"city": city, **_WEATHER[city]}


# ---------- todo：数据放在 session.state，天然按会话隔离 ----------


def todo(args: dict, ctx: ToolContext) -> dict | list | str:
    todos: list[dict] = ctx.state.setdefault("todos", [])
    action = args["action"]
    if action == "list":
        return todos or "待办列表为空"
    if action == "add":
        text = args.get("text", "").strip()
        if not text:
            raise ToolError("add 需要非空的 text")
        # 自增 id 单独存，不用 len(todos)+1：否则以后支持删除时 id 会重复。
        next_id = ctx.state.get("todo_next_id", 1)
        ctx.state["todo_next_id"] = next_id + 1
        item = {"id": next_id, "text": text, "done": False}
        todos.append(item)
        return item
    # action == "done"（enum 已在 Schema 校验阶段保证只有这三种）
    for item in todos:
        if item["id"] == args.get("id"):
            item["done"] = True
            return item
    raise ToolError(f"没有 id 为 {args.get('id')} 的待办")


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.tool(
        "calculator",
        "计算数学表达式。支持 + - * / // % ** 括号，以及 sqrt/abs/round/min/max。",
        {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "如 (3 + 5) * 2"}},
            "required": ["expression"],
        },
        idempotent=True,
    )(lambda args, ctx: calculate(args["expression"]))

    registry.tool(
        "search",
        "搜索资料，返回若干条标题和摘要。",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "top_k": {"type": "integer", "description": "返回条数，默认 3"},
            },
            "required": ["query"],
        },
        idempotent=True,
    )(lambda args, ctx: search(args["query"], args.get("top_k", 3)))

    registry.tool(
        "weather",
        "查询某个城市当前的天气。",
        {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市中文名，如 广州"}},
            "required": ["city"],
        },
        idempotent=True,
    )(lambda args, ctx: weather(args["city"]))

    registry.tool(
        "todo",
        "管理当前会话的待办：add 新增（需 text），list 查看全部，done 标记完成（需 id）。",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "done"]},
                "text": {"type": "string", "description": "待办内容，add 时必填"},
                "id": {"type": "integer", "description": "待办 id，done 时必填"},
            },
            "required": ["action"],
        },
        idempotent=False,  # add 重试会产生重复待办
    )(todo)

    return registry
