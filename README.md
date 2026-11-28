# ARCA · Apertus 8B

Private chat and image inference using Swiss AI's multimodal Apertus v1.5 8B. The service loads the native Transformers checkpoint once. Clients use model ID `swiss-ai/Apertus-v1.5-8B`.

## Start on a Linux GPU host

Use x86-64 Linux, Python 3.12, uv, and an NVIDIA driver compatible with CUDA 13.0 and BF16. The checkpoint contains approximately 18.1 GB of tensors before CUDA workspace and generation memory. The default device is `cuda:0`.

1. Obtain access to Swiss AI’s gated Hugging Face model from your own approved account. On the host, download this exact native conversion to private storage, leaving all shard names and tokenizer files intact.

   ```sh
   hf download swiss-ai/Apertus-v1.5-8B --revision 3b9f74b85572c52584f53c8bc56639d4516fcc12 --local-dir "$APERTUS_CHECKPOINT"
   ```

   Set `APERTUS_CHECKPOINT` to the absolute destination **before** running this command. The download requires network access and your own Hugging Face credentials. Model loading subsequently reads local files and checks the architecture configuration and weight index against the pinned revision.

2. Copy `.env.example` to `.env` with permissions `0600`, set the checkpoint path, and supply an independently generated private `APERTUS_API_KEY` (32 or more random ASCII characters). The catalogue gateway uses the same secret. Keep the host interface loopback and use an authenticated private network or SSH tunnel for remote clients.

3. On the provisioned GPU host, select a launch method.

   ```sh
   # Native uv runner
   uv sync --locked --no-dev
   uv run --locked --env-file .env python -m src.serve

   # Docker with NVIDIA Container Toolkit and a read-only checkpoint mount
   docker compose up --build -d
   ```

   For the container, grant read and directory traversal access to UID 10001 on the mounted weights. The published host port defaults to `8008`. Waiting for `GET /health` to return HTTP 200 also waits for the native model to finish loading.

## Call the API

Export `APERTUS_API_KEY` and set `APERTUS_BASE_URL` to the service address ending in `/v1`. For a local tunnel to the default port, use `http://127.0.0.1:8008/v1`.

```sh
curl -fsS "$APERTUS_BASE_URL/models" -H "Authorization: Bearer $APERTUS_API_KEY"
curl -fsS "$APERTUS_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $APERTUS_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"swiss-ai/Apertus-v1.5-8B","messages":[{"role":"user","content":"Name the capital of Switzerland in one word."}],"max_tokens":16,"temperature":0}'
```

Set `stream` to `true` for OpenAI-compatible SSE deltas and the final `[DONE]` event. The server accepts system, user and assistant messages with text content. User messages may also include an inline image part.

```json
{"type":"image_url","image_url":{"url":"data:image/png;base64,<encoded-image>"}}
```

The model receives the decoded image and text using its own multimodal processor and chat template. Each request supports two PNG, JPEG or WebP images, an 8 MiB body, 8,192 tokens across prompt and output, and up to 1,024 new tokens. A busy replica returns HTTP 429 with `Retry-After`. The chat API returns generated text. The catalogue classifier applies its separate six-label validation and evaluation policy.

## Test the protocol without downloading weights

FastAPI's test client drives the application with an injected test-only generator and an in-memory PNG. Use a small Python environment for these tests; GPU and framework packages load when the real service starts.

```sh
uv run --isolated --no-project --python 3.12 --with fastapi==0.165.0 --with httpx==0.29.0 --with Pillow==13.0.0 python -B -m unittest discover -s tests -v
```
