import time
import unittest

from miniagent import Tool, ToolContext, ToolError, ToolRegistry, build_default_registry
from miniagent.builtin_tools import calculate
from miniagent.tools import validate


def ctx(state=None) -> ToolContext:
    return ToolContext("u", "s", {} if state is None else state)


class ValidateTest(unittest.TestCase):
    SCHEMA = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "mode": {"type": "string", "enum": ["a", "b"]},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name"],
    }

    def test_valid(self):
        self.assertEqual(validate(self.SCHEMA, {"name": "x", "count": 2, "mode": "a", "tags": ["t"]}), [])

    def test_missing_required(self):
        self.assertIn("缺少必填参数 name", validate(self.SCHEMA, {})[0])

    def test_wrong_type(self):
        self.assertIn("args.count 应为 integer", validate(self.SCHEMA, {"name": "x", "count": "2"})[0])

    def test_bool_is_not_integer(self):
        self.assertEqual(len(validate(self.SCHEMA, {"name": "x", "count": True})), 1)

    def test_enum(self):
        self.assertIn("args.mode", validate(self.SCHEMA, {"name": "x", "mode": "c"})[0])

    def test_unknown_property(self):
        self.assertIn("未定义的参数 extra", validate(self.SCHEMA, {"name": "x", "extra": 1})[0])

    def test_array_items(self):
        self.assertIn("args.tags[1]", validate(self.SCHEMA, {"name": "x", "tags": ["ok", 3]})[0])

    def test_reports_all_errors_at_once(self):
        self.assertEqual(len(validate(self.SCHEMA, {"count": "2", "extra": 1})), 3)


class RegistryTest(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {}}

    def test_duplicate_name_rejected(self):
        registry = ToolRegistry()
        registry.register(Tool("t", "d", self.SCHEMA, lambda a, c: "x"))
        with self.assertRaises(ValueError):
            registry.register(Tool("t", "d", self.SCHEMA, lambda a, c: "x"))

    def test_schema_must_be_object(self):
        with self.assertRaises(ValueError):
            ToolRegistry().register(Tool("t", "d", {"type": "string"}, lambda a, c: "x"))

    def test_specs_expose_name_description_schema(self):
        specs = build_default_registry().specs()
        self.assertEqual([s["name"] for s in specs], ["calculator", "search", "weather", "todo"])
        for spec in specs:
            self.assertEqual(set(spec), {"name", "description", "parameters"})

    def test_unknown_tool(self):
        result = build_default_registry().execute("nope", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("未知工具", result.content)

    def test_invalid_args_are_not_executed(self):
        called = []
        registry = ToolRegistry()
        registry.tool("t", "d", {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]})(
            lambda a, c: called.append(a)
        )
        result = registry.execute("t", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("参数不合法", result.content)
        self.assertEqual(called, [])

    def test_tool_exception_becomes_failed_result(self):
        registry = ToolRegistry()

        @registry.tool("boom", "d", self.SCHEMA)
        def boom(args, c):
            raise RuntimeError("炸了")

        result = registry.execute("boom", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("RuntimeError", result.content)

    def test_non_string_output_is_json_encoded(self):
        registry = ToolRegistry()
        registry.tool("t", "d", self.SCHEMA)(lambda a, c: {"城市": "广州"})
        self.assertEqual(registry.execute("t", {}, ctx()).content, '{"城市": "广州"}')

    def _slow_registry(self, idempotent: bool):
        calls = []
        registry = ToolRegistry()

        def slow(args, c):
            calls.append(1)
            time.sleep(0.2)
            return "done"

        registry.register(Tool("slow", "d", self.SCHEMA, slow, idempotent=idempotent, timeout_s=0.05))
        return registry, calls

    def test_timeout_retries_idempotent_tool_once(self):
        registry, calls = self._slow_registry(idempotent=True)
        result = registry.execute("slow", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("超时", result.content)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(calls), 2)

    def test_timeout_never_retries_non_idempotent_tool(self):
        registry, calls = self._slow_registry(idempotent=False)
        result = registry.execute("slow", {}, ctx())
        self.assertFalse(result.ok)
        self.assertIn("非幂等", result.content)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(len(calls), 1)


class CalculatorTest(unittest.TestCase):
    def test_arithmetic(self):
        cases = {
            "1 + 2 * 3": "7",
            "(1 + 2) * 3": "9",
            "10 / 4": "2.5",
            "6 / 3": "2",
            "7 // 2": "3",
            "7 % 4": "3",
            "2 ** 10": "1024",
            "-5 + 2": "-3",
            "sqrt(16) + abs(-2)": "6",
            "round(3.14159, 2)": "3.14",
            "max(1, 2, 3) - min(4, 5)": "-1",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(calculate(expression), expected)

    def test_rejects_anything_that_is_not_arithmetic(self):
        dangerous = [
            "__import__('os').system('echo hi')",
            "open('/etc/passwd').read()",
            "(1).__class__",
            "[1, 2][0]",
            "x + 1",
            "'a' * 3",
            "abs(x=1)",
        ]
        for expression in dangerous:
            with self.subTest(expression=expression), self.assertRaises(ToolError):
                calculate(expression)

    def test_errors_are_tool_errors(self):
        for expression in ["1 / 0", "1 +", "9 ** 9 ** 9", "sqrt(-1)", "1" * 201]:
            with self.subTest(expression=expression), self.assertRaises(ToolError):
                calculate(expression)


class BuiltinToolsTest(unittest.TestCase):
    def setUp(self):
        self.registry = build_default_registry()

    def test_search_hit_and_miss(self):
        hit = self.registry.execute("search", {"query": "Redis 滑动窗口限流怎么做"}, ctx())
        self.assertTrue(hit.ok)
        self.assertIn("ZSET", hit.content)
        miss = self.registry.execute("search", {"query": "完全无关的内容"}, ctx())
        self.assertTrue(miss.ok)
        self.assertIn("没有找到", miss.content)

    def test_search_top_k(self):
        result = self.registry.execute("search", {"query": "agent 缓存 限流 周报", "top_k": 2}, ctx())
        self.assertEqual(result.content.count('"title"'), 2)

    def test_weather(self):
        ok = self.registry.execute("weather", {"city": "广州"}, ctx())
        self.assertTrue(ok.ok)
        self.assertIn("多云", ok.content)
        unknown = self.registry.execute("weather", {"city": "火星"}, ctx())
        self.assertFalse(unknown.ok)
        self.assertIn("暂不支持", unknown.content)

    def test_todo_lifecycle(self):
        state = {}
        self.assertIn("为空", self.registry.execute("todo", {"action": "list"}, ctx(state)).content)
        self.registry.execute("todo", {"action": "add", "text": "带伞"}, ctx(state))
        self.registry.execute("todo", {"action": "add", "text": "写周报"}, ctx(state))
        self.assertEqual([t["id"] for t in state["todos"]], [1, 2])
        done = self.registry.execute("todo", {"action": "done", "id": 1}, ctx(state))
        self.assertTrue(done.ok)
        self.assertEqual([t["done"] for t in state["todos"]], [True, False])

    def test_todo_errors(self):
        state = {}
        self.assertFalse(self.registry.execute("todo", {"action": "add"}, ctx(state)).ok)
        self.assertFalse(self.registry.execute("todo", {"action": "done", "id": 9}, ctx(state)).ok)
        self.assertFalse(self.registry.execute("todo", {"action": "delete"}, ctx(state)).ok)
        self.assertEqual(state.get("todos", []), [])


if __name__ == "__main__":
    unittest.main()
