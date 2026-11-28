"""Exercise the HTTP boundary without model weights. The fixture is injected explicitly."""
import base64
from io import BytesIO
from threading import Event
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from src.config import Config, MODEL_ID, REVISION
from src.serve import GenerationStream, build_app

TEST_KEY = "unittest-" * 6
AUTH = {"Authorization": "Bearer " + TEST_KEY}


class Fixture:
    def prepare(self, chat):
        self.messages = chat.messages
        return {}

    def generate(self, chat, inputs):
        yield "Hello", None
        yield " world", None
        yield "", "stop"


class ChatTest(unittest.TestCase):
    def setUp(self):
        self.runtime = Fixture()
        self.client = TestClient(build_app(Config(TEST_KEY, None, "", 0, ""), self.runtime))
        self.request = {"model": MODEL_ID, "messages": [{"role": "user", "content": "Hello"}]}

    def post(self, body):
        return self.client.post("/v1/chat/completions", json=body, headers=AUTH)

    def test_ready_models_and_key(self):
        self.assertEqual(self.client.get("/health").json()["revision"], REVISION)
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        self.assertEqual(self.client.post("/v1/chat/completions", json=self.request).status_code, 401)
        self.assertEqual(self.client.get("/v1/models", headers=AUTH).json()["data"][0]["id"], MODEL_ID)
        self.assertEqual(self.client.post("/load_model", json={}, headers=AUTH).status_code, 404)

    def test_normal_and_streamed_generation(self):
        response = self.post(self.request)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "Hello world")
        self.assertEqual(response.json()["model"], MODEL_ID)
        response = self.post({**self.request, "stream": True})
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertIn('"content": "Hello"', response.text)
        self.assertIn('"finish_reason": "stop"', response.text)
        self.assertTrue(response.text.endswith("data: [DONE]\n\n"))
        self.assertEqual(self.post(self.request).status_code, 200)

    def test_only_inline_images(self):
        buf = BytesIO()
        Image.new("RGBA", (2, 2), (255, 0, 0, 0)).save(buf, format="PNG")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}
        self.request["messages"][0]["content"] = [image, {"type": "text", "text": "Inspect"}]
        self.assertEqual(self.post(self.request).status_code, 200)
        self.assertEqual(self.runtime.messages[0]["content"][0]["image"].getpixel((0,0)), (255,255,255))
        for address in ("https://example.org/a.jpg", "/etc/passwd", "data:image/png;base64,invalid!"):
            image["image_url"]["url"] = address
            self.assertEqual(self.post(self.request).status_code, 400)

    def test_validation_survives_bad_input(self):
        for invalid in ({"model": "wrong"}, {"stream": 1}, {"max_tokens": 0}, {"temperature": 4}, {"temperature": 10**500},
                        {"messages": []}, {"messages": [{"role": "user", "content": ["invalid"]}]}):
            self.assertEqual(self.post({**self.request, **invalid}).status_code, 400)
        self.assertEqual(self.post(self.request).status_code, 200)

    def test_interrupted_stream_releases_resources(self):
        import asyncio
        cleaned = Event()

        def content():
            yield "first response"

        async def disconnected_send(event):
            if event["type"] == "http.response.body":
                raise OSError("test client disconnected")

        async def receive():
            return {"type": "http.disconnect"}

        response = GenerationStream(content(), cleaned.set)
        from starlette.requests import ClientDisconnect
        with self.assertRaises(ClientDisconnect):
            asyncio.run(response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, disconnected_send))
        self.assertTrue(cleaned.is_set())

    def test_concurrent_request_can_retry(self):
        import threading
        started, finish = Event(), Event()
        def slow(chat, inputs):
            started.set()
            finish.wait(5)
            yield "done", None
            yield "", "stop"
        self.runtime.generate = slow
        thread = threading.Thread(target=lambda: self.post(self.request))
        thread.start()
        try:
            self.assertTrue(started.wait(5))
            response = self.post(self.request)
            self.assertEqual(response.status_code, 429)
            self.assertIn("retry-after", response.headers)
        finally:
            finish.set()
            thread.join(5)
        self.assertEqual(self.post(self.request).status_code, 200)


if __name__ == "__main__":
    unittest.main()
