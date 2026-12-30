"""用本地起的假 HTTP 服务测 OpenAICompatLLM 的请求格式、重试和错误处理（不访问外网、不需要真实 key）。"""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from miniagent import LLMError, OpenAICompatLLM


class FakeServer:
    """按预设的 (status, body) 列表依次响应，并记录收到的请求。"""

    def __init__(self, responses: list[tuple[int, str]]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append(
                    {"path": self.path, "auth": self.headers.get("Authorization"), "body": json.loads(body)}
                )
                status, payload = outer.responses.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload.encode("utf-8"))

            def log_message(self, *args):  # 不往测试输出里打访问日志
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        # poll_interval 调小：shutdown() 要等一个轮询周期，默认 0.5s 会让每个用例白等半秒
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def ok_body(content: str) -> str:
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]})


@mock.patch("miniagent.llm.time.sleep", lambda seconds: None)  # 跳过退避等待，测试不用真的睡
class OpenAICompatLLMTest(unittest.TestCase):
    def serve(self, responses) -> tuple[FakeServer, OpenAICompatLLM]:
        server = FakeServer(responses)
        self.addCleanup(server.close)
        return server, OpenAICompatLLM(api_key="test-key", base_url=server.base_url, model="test-model")

    def test_request_format_and_response_parsing(self):
        server, llm = self.serve([(200, ok_body("你好"))])
        self.assertEqual(llm.complete([{"role": "user", "content": "hi"}]), "你好")
        request = server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["auth"], "Bearer test-key")
        self.assertEqual(request["body"]["model"], "test-model")
        self.assertEqual(request["body"]["messages"], [{"role": "user", "content": "hi"}])

    def test_temperature_is_only_sent_when_configured(self):
        server, llm = self.serve([(200, ok_body("a")), (200, ok_body("b"))])
        llm.complete([])
        llm.temperature = 0
        llm.complete([])
        self.assertNotIn("temperature", server.requests[0]["body"])
        self.assertEqual(server.requests[1]["body"]["temperature"], 0)

    def test_retries_on_5xx_and_429_then_succeeds(self):
        server, llm = self.serve([(500, "oops"), (429, "slow down"), (200, ok_body("ok"))])
        self.assertEqual(llm.complete([]), "ok")
        self.assertEqual(len(server.requests), 3)

    def test_gives_up_after_max_retries(self):
        server, llm = self.serve([(503, "down")] * 3)
        with self.assertRaisesRegex(LLMError, "HTTP 503"):
            llm.complete([])
        self.assertEqual(len(server.requests), 3)  # 1 次 + 2 次重试

    def test_does_not_retry_client_errors(self):
        server, llm = self.serve([(401, "bad key")])
        with self.assertRaisesRegex(LLMError, "HTTP 401"):
            llm.complete([])
        self.assertEqual(len(server.requests), 1)

    def test_malformed_response_raises_llm_error(self):
        for payload in ["not json", "{}", '{"choices": []}']:
            with self.subTest(payload=payload):
                _, llm = self.serve([(200, payload)])
                with self.assertRaises(LLMError):
                    llm.complete([])

    def test_connection_failure_raises_llm_error(self):
        llm = OpenAICompatLLM(api_key="k", base_url="http://127.0.0.1:9", model="m", max_retries=1)
        with self.assertRaisesRegex(LLMError, "网络错误"):
            llm.complete([])

    def test_missing_configuration_is_reported(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(LLMError, "LLM_API_KEY"):
                OpenAICompatLLM()


if __name__ == "__main__":
    unittest.main()
