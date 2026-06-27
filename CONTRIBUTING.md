# Contributing to artesian-langchain

Thank you for your interest in contributing!

## Developer Certificate of Origin (DCO)

This project uses the [Developer Certificate of Origin (DCO)](https://developercertificate.org/).
All commits must be signed off with `git commit --signoff` (or `-s`), which adds a
`Signed-off-by` trailer to your commit message certifying that you wrote the code or
have the right to submit it under the Apache-2.0 license.

```
Signed-off-by: Your Name <your.email@example.com>
```

## Setup

```bash
# Install uv if you do not have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install all dev dependencies
uv sync --all-extras

# Run the full check suite
uv run ruff format --check
uv run ruff check
uv run mypy src
uv run pytest
```

## Pull Request Guidelines

- Keep PRs focused — one logical change per PR
- Add tests for new behavior; keep existing tests green
- Follow the existing code style (ruff enforces it)
- All code, comments, commit messages, and documentation must be in English
- Sign off every commit (DCO requirement above)

## Reporting Issues

Please open an issue at https://github.com/aquifer-labs/artesian-langchain/issues with
a minimal reproducible example, the artesian version (`artesian --version`), and Python version.
