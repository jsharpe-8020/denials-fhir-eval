# Contributing to denials-fhir-eval

Thank you for contributing to `denials-fhir-eval`. Please read `CODE_OF_CONDUCT.md` before participating.

## Zero-PHI & Stdlib Rules

- Pure Python 3.9+ standard library only — zero third-party runtime dependencies.
- **Zero PHI, zero real organization names, and zero API keys** in datasets, tests, or benchmarks.

## Running Checks

```bash
python3 -m unittest discover -s . -v
python3 eval_runner.py --data data/handwritten_seed_v2.jsonl --runs 3
python3 eval_runner.py --explain-json -
```

## Pull Request Guidelines

- Add deterministic unit or red-team tests for every bug fix or gate change.
- Keep `regrade --offline` byte-for-byte reproducible across published `benchmarks/v2-*.json` artifacts.
- Report security issues privately to `hello@8020lab.com`.
