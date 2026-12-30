# Quality Gates

These gates keep PCB Defect Inspector professional as it grows from an MVP into a research and engineering portfolio project.

## Definition of ready

A task is ready when it has:

- a clear user, research, or engineering purpose;
- acceptance criteria that can be checked;
- known data, compute, and dependency constraints;
- a planned test, benchmark, or documentation update.

## Definition of done

A change is done only when:

- the implementation is complete and readable;
- unit tests cover new behaviour and important failure cases;
- the full test suite passes locally;
- GitHub Actions passes on supported Python versions;
- README, roadmap, changelog, or research log is updated when behaviour or claims change;
- generated outputs and private data are not committed;
- limitations are stated plainly.

## Commit standard

Use Conventional Commit prefixes:

- `feat:` new capability
- `fix:` bug fix
- `test:` test-only change
- `docs:` documentation
- `refactor:` behaviour-preserving restructuring
- `perf:` measured performance improvement
- `ci:` continuous-integration change
- `chore:` maintenance

Each commit should contain one coherent change. Empty commits, formatting-only churn, and artificial activity are not accepted.

## Experiment standard

Every reported experiment must record:

- dataset or generator version;
- train/validation/test split;
- seed and configuration;
- model or baseline;
- image-level and pixel-level metrics where applicable;
- runtime or latency when deployment is discussed;
- representative successes and failures;
- whether data is synthetic, public, or real.

A result without this context is treated as exploratory, not as a headline claim.

## Benchmark integrity

- Never tune a threshold on the final test split and report it as unbiased performance.
- Never compare methods on different splits without saying so.
- Never present aligned synthetic-reference results as factory performance.
- Keep failed experiments in the research log when they change a design decision.

## Release standard

A release requires:

- passing CI;
- updated `CHANGELOG.md`;
- version bump in `pyproject.toml` and package metadata;
- release notes with highlights, breaking changes, and known limitations;
- a reproducible command for the headline demo or benchmark.

## Review standard

Large model, dataset, or architecture changes should be developed on a branch and reviewed through a pull request, even when the project has one maintainer. Small documentation and maintenance changes may go directly to `main` after tests pass.

## Static checks and coverage

Run before every push:

```bash
pip install ruff mypy coverage
ruff check src tests
PYTHONPATH=src mypy src/pcb_defect_inspector
PYTHONPATH=src coverage run -m unittest discover -s tests
coverage report
```

Configuration lives in `pyproject.toml` (`[tool.ruff]`, `[tool.mypy]`,
`[tool.coverage.*]`). FastAPI `File`/`Form` defaults and embedded HTML
templates have documented per-file lint exceptions.

Measured 2026-12-31: ruff clean, mypy clean (23 source files), 28 tests
passing, branch coverage **62%** overall. Coverage is dragged down by
`cli.py` and `deeppcb_classifier.py`, which are exercised through benchmark
runs rather than unit tests; core modules (synthetic, metrics, models,
detector, classifier) are at 87–100%.

GitHub Actions currently runs the test suite on Python 3.11/3.12. Adding
ruff/mypy steps to `.github/workflows/tests.yml` is the next CI change; it
must be made through the GitHub web editor because the API integration
cannot write workflow files.
