# Contributing

## Setup

```bash
git clone https://github.com/byanof/DOPPEL
cd DOPPEL
python3.11 -m venv .venv
source .venv/bin/activate
make install
pre-commit install
```

## Branch Naming

- Feature: `feature/<name>`
- Bugfix: `fix/<name>`
- Calibration: `cal/<name>`

## Commit Format

Conventional Commits:

```
<type>: <description>

[optional body]
```

Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `cal`

## PR Rules

1. All tests pass: `make check`
2. No lint errors
3. Accuracy gate: TAR@0.01 FAR must not regress
4. Add tests for new functionality
5. Update docs for API changes

## Testing

```bash
make test        # pytest with coverage
make lint        # ruff check
make typecheck   # mypy
make check       # all three
```

Test images go in `tests/fixtures/` (not committed).
