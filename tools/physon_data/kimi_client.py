import json
import os
import time
from pathlib import Path

import requests


class KimiClient:
    def __init__(self, base_url=None, model=None, timeout=180):
        self.api_key = os.environ.get("KIMI_API_KEY", "")
        if not self.api_key:
            raise ValueError("KIMI_API_KEY is required")
        self.base_url = (base_url or os.environ.get("KIMI_BASE_URL") or "https://api.kimi.com/coding/v1").rstrip("/")
        self.model = model or os.environ.get("KIMI_MODEL") or "k3.2-flash"
        self.timeout = timeout

    def chat_json(self, messages, max_tokens=8000, reasoning_effort="low"):
        body = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
        }
        last_error = None
        for attempt in range(5):
            try:
                r = requests.post(
                    self.base_url + "/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                    timeout=self.timeout,
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                if r.status_code != 200:
                    raise ValueError(f"HTTP {r.status_code}: {r.text[:500]}")
                payload = r.json()
                content = payload["choices"][0]["message"].get("content") or ""
                return {"data": extract_json(content), "raw_content": content, "usage": payload.get("usage"), "model": payload.get("model", self.model)}
            except Exception as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Kimi request failed: {last_error}")


def extract_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [p for p in (text.find("{"), text.find("[")) if p >= 0]
    if not starts:
        raise ValueError(f"No JSON in model output: {text[:300]}")
    start = min(starts)
    decoder = json.JSONDecoder()
    value, _ = decoder.raw_decode(text[start:])
    return value
