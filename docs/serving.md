# Serving Flume

## Run the demo with Python

Use Python 3.11 or later and run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m uvicorn --factory --app-dir examples demo:create_demo_app
```

In another terminal, register the sample document and copy its `pack_id`.

```sh
.venv/bin/flume pack create --tenant demo examples/policy.txt
PACK_ID='pack_…'
.venv/bin/flume warm --tenant demo "$PACK_ID"
.venv/bin/flume ask --tenant demo "$PACK_ID" 'When can I request a refund?'
```

The demo worker sends a fixed completion. The API, compiler, routing, and pack registration use the same application factory as normal Flume deployments. Packs are stored in memory and disappear when the demo stops.

## Connect to vLLM

On the inference host, install vLLM for that hardware and start the model with prefix caching enabled. The example uses a public Qwen model. [vLLM installation](https://docs.vllm.ai/en/stable/getting_started/quickstart/) · [Qwen model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

```sh
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --enable-prefix-caching
```

Stop the demo if it is using port 8080. Set `FLUME_TOKENIZER_REVISION` to the full tokenizer repository commit matching the worker. The secret command below is for a local trial. Use a persistent secret from your deployment's secret manager for an ongoing service.

```sh
export FLUME_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
export FLUME_TOKENIZER_ID="$FLUME_MODEL_ID"
export FLUME_TOKENIZER_REVISION='your-tokenizer-commit-sha'
export FLUME_CACHE_SALT_SECRET="$(.venv/bin/python -c 'import secrets; print(secrets.token_hex(32))')"
export FLUME_VLLM_WORKERS=http://127.0.0.1:8000
.venv/bin/flume serve --allow-remote-tokenizer
```

Register a new pack and use the same tenant and pack ID for warmup and completions. The server owns the model and tokenizer configuration. Add comma-separated worker URLs to `FLUME_VLLM_WORKERS` for replicas serving the same model.

## Call the v1 API

Use the registered pack ID and the tenant header. Add `"stream":true` to request server-sent events.

```sh
curl -fsS http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Flume-Tenant: demo' \
  -d "{\"pack_id\":\"$PACK_ID\",\"prompt\":\"When can I request a refund?\",\"max_tokens\":64}"
```

Put deployed services behind an authenticated private gateway that sets the authoritative tenant header. See the [deployment guide](deployment-security.md) for the trust boundary, storage, and operational checks.
