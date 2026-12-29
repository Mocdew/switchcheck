"""A model host on this machine, so that `run` can be tested without a paid call."""

from __future__ import annotations

import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply(text: str | None, *, model: str = "", finish: str = "stop") -> dict:
    return {
        "model": model,
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }


def right(model: str, prompt: str, count: int) -> dict:
    return reply(f"It is fact{prompt.split()[-1]}.")


class FakeHost:
    """`behave(model, prompt, count)` returns a reply, or (status, headers, body) for trouble.

    `count` is how many times the model has been asked this prompt, starting at 1.
    """

    def __init__(self, behave) -> None:
        self.behave = behave
        self.calls: Counter[tuple[str, str]] = Counter()
        self.requests: list[tuple[dict, dict]] = []  # Headers and body
        lock = threading.Lock()
        host = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model, prompt = body["model"], body["messages"][-1]["content"]
                with lock:
                    host.calls[model, prompt] += 1
                    count = host.calls[model, prompt]
                    host.requests.append((dict(self.headers), body))
                result = host.behave(model, prompt, count)
                status, headers, answer = result if isinstance(result, tuple) else (200, {}, result)
                if status == 200 and not answer.get("model"):
                    answer = {**answer, "model": model}
                data = json.dumps(answer).encode()
                try:
                    self.send_response(status)
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # The run was killed while it waited

            def log_message(self, *_) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
