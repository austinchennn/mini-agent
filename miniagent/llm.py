"""LLM 客户端。Agent 只依赖 complete(messages) -> str 这一个方法。

API key 只从环境变量读，代码和仓库里不出现任何密钥。
"""
from __future__ import annotations

import copy
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol, Union


class LLMError(Exception):
    """LLM 调用最终失败（重试后仍失败，或不可重试的错误）。"""


class LLMClient(Protocol):
    def complete(self, messages: list[dict]) -> str: ...


class OpenAICompatLLM:
    """调用任何 OpenAI 兼容的 /chat/completions 接口，只用标准库 urllib。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        temperature: float | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "")
        if not self.api_key or not self.model:
            raise LLMError("请先设置环境变量 LLM_API_KEY 和 LLM_MODEL（可选 LLM_BASE_URL）")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.temperature = temperature

    def complete(self, messages: list[dict]) -> str:
        payload: dict = {"model": self.model, "messages": messages}
        # 默认不传 temperature：一些较新的模型不接受自定义值，会直接返回 400。
        # 模型支持时可以设成 0，让"调不调工具"的决策更稳定。
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    data = json.load(response)
                return data["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:  # HTTPError 是 URLError 的子类，必须先捕获
                # 429 限流和 5xx 是暂时性的，值得重试；其余 4xx（密钥错、参数错）重试也没用。
                retryable = e.code == 429 or e.code >= 500
                with e:  # HTTPError 自身持有响应体的连接，读完要关掉
                    error = f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"
            except OSError as e:  # 连接失败、DNS、超时（URLError / TimeoutError 都是 OSError）
                retryable = True
                error = f"网络错误：{e}"
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
                raise LLMError(f"LLM 响应格式异常：{e!r}")
            if not retryable or attempt == self.max_retries:
                raise LLMError(error)
            time.sleep(2**attempt)  # 指数退避：1s、2s
        raise AssertionError("unreachable")


# 脚本项：固定字符串 / 根据收到的 messages 动态生成 / 要抛出的异常
ScriptItem = Union[str, Callable[[list], str], Exception]


class ScriptedLLM:
    """测试用的假 LLM：按脚本依次返回，并记录每次收到的 messages 供断言。"""

    def __init__(self, script: list[ScriptItem]) -> None:
        self._script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.calls.append(copy.deepcopy(messages))
        if not self._script:
            raise LLMError("ScriptedLLM 脚本已用完")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(messages) if callable(item) else item
