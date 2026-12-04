# Contributing

## Run the checks

From the repository root with Python 3.11 or later:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/ruff check .
.venv/bin/mypy src/flume
.venv/bin/python -m pytest --cov=flume --cov-report=term-missing
.venv/bin/python -m build
```

The test suite uses mock workers. Follow the [serving guide](docs/serving.md) to try the CLI against a running demo service.

## Propose a change

Use [Discussions](https://github.com/shamsu07/flume/discussions) for questions and [Issues](https://github.com/shamsu07/flume/issues) for actionable bugs or feature requests. Follow the [security policy](SECURITY.md) for private reports.

Keep pull requests focused and include what you tested. For performance changes, include the workload, model and tokenizer revisions, worker topology, and raw measurement report. Update the user-facing documentation if setup or behavior changes. Submissions follow the repository's [Apache 2.0 license](LICENSE) and [code of conduct](CODE_OF_CONDUCT.md).
