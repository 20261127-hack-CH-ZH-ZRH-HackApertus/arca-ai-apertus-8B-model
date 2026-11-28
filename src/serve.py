"""Authenticated OpenAI-compatible endpoints for a pinned, offline Apertus replica."""
from hmac import compare_digest
import json
from threading import Lock
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from anyio import CancelScope

from .chat import Chat, MAX_BODY
from .config import Config, MODEL_ID, REVISION
from .runtime import NativeApertus


class GenerationStream(StreamingResponse):
    """Release the GPU lease after completion, disconnect, or response write failure."""

    def __init__(self, content, cleanup):
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await run_in_threadpool(self.cleanup)


def build_app(config, model):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    active = Lock()

    @app.middleware("http")
    async def check_token(request: Request, call_next):
        if request.url.path != "/health":
            tokens = request.headers.getlist("authorization")
            expected = f"Bearer {config.api_key}".encode()
            if len(tokens) != 1 or not compare_digest(tokens[0].encode(), expected):
                return JSONResponse({"error": {"message": "Invalid bearer token."}}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"status": "ready", "model": MODEL_ID, "revision": REVISION}

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"object": "model", "id": MODEL_ID, "created": 0, "owned_by": "swiss-ai"}]}

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise HTTPException(415, "Send application/json.")
        if not active.acquire(blocking=False):
            raise HTTPException(429, "Replica is generating a response.", headers={"Retry-After": "2"})
        transferred = False
        try:
            buf = bytearray()
            async for block in request.stream():
                if len(buf) + len(block) > MAX_BODY:
                    raise HTTPException(413, "Request exceeds the body limit.")
                buf.extend(block)
            try:
                chat = await run_in_threadpool(lambda: Chat.parse(json.loads(buf)))
                inputs = await run_in_threadpool(model.prepare, chat)
            except (ValueError, TypeError, RecursionError) as exc:
                raise HTTPException(400, "Invalid messages, model, generation settings or input length.") from exc
            response = {"id": f"chatcmpl-{uuid.uuid4().hex}", "model": MODEL_ID, "created": int(time.time())}
            generation = model.generate(chat, inputs)

            def render():
                text = []
                reason = "stop"
                for piece, end in generation:
                    if end:
                        reason = end
                    else:
                        text.append(piece)
                return {"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                        "finish_reason": reason}

            if not chat.stream:
                return {**response, "object": "chat.completion", "choices": [await run_in_threadpool(render)]}

            def stream():
                def chunk(delta, end=None):
                    choice = {"index": 0, "delta": delta, "finish_reason": end}
                    return "data: " + json.dumps({**response, "object": "chat.completion.chunk",
                                                   "choices": [choice]}, ensure_ascii=False) + "\n\n"
                yield chunk({"role": "assistant"})
                try:
                    for piece, end in generation:
                        yield chunk({} if end else {"content": piece}, end)
                except RuntimeError:
                    yield 'data: {"error":{"message":"Native model generation failed."}}\n\n'
                yield "data: [DONE]\n\n"

            def cleanup():
                try:
                    generation.close()
                finally:
                    active.release()

            reply = GenerationStream(stream(), cleanup)
            transferred = True
            return reply
        finally:
            if not transferred:
                active.release()

    return app


def main():
    import uvicorn
    config = Config.from_env()
    app = build_app(config, NativeApertus(config))
    uvicorn.run(app, host=config.host, port=config.port, access_log=False)


if __name__ == "__main__":
    main()
