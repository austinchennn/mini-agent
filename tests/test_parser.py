import unittest

from miniagent.parser import ParseError, parse_llm_output


class ParserTest(unittest.TestCase):
    def test_tool_call(self):
        out = parse_llm_output('{"thought": "要算数", "action": "tool", "tool": "calculator", "args": {"expression": "1+1"}}')
        self.assertFalse(out.is_final)
        self.assertEqual(out.thought, "要算数")
        self.assertEqual(out.tool, "calculator")
        self.assertEqual(out.args, {"expression": "1+1"})

    def test_final_answer(self):
        out = parse_llm_output('{"thought": "直接答", "action": "final", "answer": "你好"}')
        self.assertTrue(out.is_final)
        self.assertEqual(out.answer, "你好")
        self.assertEqual(out.thought, "直接答")

    def test_code_fence_and_surrounding_prose(self):
        text = '好的，我来查一下：\n```json\n{"thought": "t", "action": "tool", "tool": "weather", "args": {"city": "广州"}}\n```\n稍等。'
        out = parse_llm_output(text)
        self.assertEqual(out.tool, "weather")
        self.assertEqual(out.args, {"city": "广州"})

    def test_braces_inside_string_do_not_break_extraction(self):
        out = parse_llm_output('{"thought": "t", "action": "final", "answer": "用 {name} 做占位符，结尾是 }"}')
        self.assertEqual(out.answer, "用 {name} 做占位符，结尾是 }")

    def test_skips_json_without_action(self):
        text = '示例 {"a": 1} 之后才是真正的输出 {"action": "final", "answer": "ok"}'
        self.assertEqual(parse_llm_output(text).answer, "ok")

    def test_plain_text_is_treated_as_final_answer(self):
        out = parse_llm_output("你好，有什么可以帮你？")
        self.assertTrue(out.is_final)
        self.assertEqual(out.answer, "你好，有什么可以帮你？")
        self.assertEqual(out.thought, "")

    def test_args_default_to_empty_dict(self):
        self.assertEqual(parse_llm_output('{"action": "tool", "tool": "todo"}').args, {})

    def test_invalid_outputs_raise(self):
        bad_outputs = [
            "",
            "   ",
            '{"thought": "少了右括号", "action": "final", "answer": "x"',
            '{"thought": "没有 action"}',
            '{"action": "dance"}',
            '{"action": "final"}',
            '{"action": "final", "answer": ""}',
            '{"action": "tool"}',
            '{"action": "tool", "tool": 123}',
            '{"action": "tool", "tool": "calculator", "args": "1+1"}',
        ]
        for text in bad_outputs:
            with self.subTest(text=text), self.assertRaises(ParseError):
                parse_llm_output(text)


if __name__ == "__main__":
    unittest.main()
