<p align="center">
  <img src="assets/flume-mark.png" width="120" height="120" alt="Flume's curved water channel mark">
</p>
<h1 align="center">Flume</h1>
<p align="center">Reusable context packs and worker affinity for vLLM.</p>
<p align="center">
  <a href="https://github.com/shamsu07/flume/actions/workflows/ci.yml"><img src="https://github.com/shamsu07/flume/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-166ccb" alt="Apache 2.0 license"></a>
</p>

Flume is a self-hosted proxy for applications that repeatedly query the same documents. Register text chunks once, then send a pack ID with each question. Flume builds a stable token prefix and routes the pack to a consistent healthy worker so vLLM can reuse a matching entry in its prefix cache.

## Try Flume

Start the demo from a clone of this repository with Docker Compose v2.

```sh
docker compose -f compose.demo.yml up --build --wait
docker compose -f compose.demo.yml exec -T flume flume pack create --tenant demo examples/policy.txt
```

Copy the returned `pack_id` into `PACK_ID`, then send a question.

```sh
PACK_ID='pack_…'
docker compose -f compose.demo.yml exec -T flume \
  flume ask --tenant demo "$PACK_ID" 'When can I request a refund?'
```

The demo gives a fixed answer using an in-process worker and an in-memory database. It runs without a GPU or model download. Flume's interactive API is at [localhost:8080/docs](http://localhost:8080/docs).

Stop the demo with `docker compose -f compose.demo.yml down`. For a Python-only demo or a real inference worker, see [Serving Flume](docs/serving.md).

## How it fits

Your application supplies the document chunks, Flume compiles and stores the prefix, and vLLM serves completions. Start with Flume's default health-aware affinity policy. Use a pinned tokenizer revision that matches your worker. Tenant identity comes from a trusted, authenticated gateway in a deployed service.

- [Architecture](docs/architecture.md)
- [Configuration](docs/configuration.md)
- [Deployment and security](docs/deployment-security.md)
- [Failure semantics](docs/failure-semantics.md)

## Performance

The published baseline measures the local proxy with mock workers. The benchmark guide covers paired runs, worker topology, cache evidence, and the setup required for a real GPU comparison. [Benchmark guide](docs/benchmarks.md) · [Published baseline](benchmarks/results/proxy-overhead.md)

## Contribute

[Contributing guide](CONTRIBUTING.md) · [Questions](https://github.com/shamsu07/flume/discussions) · [Security reporting](SECURITY.md) · [Changelog](CHANGELOG.md)

Flume is licensed under [Apache 2.0](LICENSE).
