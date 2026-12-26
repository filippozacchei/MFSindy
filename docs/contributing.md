# Contributing

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

```bash
pytest                  # the test suite (tests/), about 15 s
nox -s tests            # the same in a clean environment
mkdocs build --strict   # the documentation site
ruff check .            # lint; settings in pyproject.toml
```

`pre-commit install` runs ruff and basic file checks on each commit. Notebook outputs are kept:
the documentation renders the notebooks as saved.

GitHub Actions runs the tests on every push and pull request (`.github/workflows/tests.yml`) and
builds the documentation (`docs.yml`); `mkdocs-deploy.yml` publishes it from `main`.

## Changing an experiment

Each case's pipeline is in `examples/<case>/main<part>.py` and its notebook imports from it, so a
change made in one place reaches both. Runs are seeded by their index: after a change that is not
meant to affect results, rerun a couple of runs (`python main1.py --runs 2`) and compare them with
the first rows of the committed table (`git diff examples/<case>/results/`), then restore the table
with `git checkout`.

## Documentation

The pages are Markdown under `docs/`, rendered with MkDocs Material. The notebooks in the site are
symbolic links from `docs/notebooks/` to `examples/`, rendered as saved (not executed): rerun a
notebook and save it after changing what it shows.

1. Add or edit a page under `docs/`, and list it in the `nav` of `mkdocs.yml`.
2. Run `mkdocs serve` and check the page renders.
3. Images go under `docs/assets/images/`, referenced by relative path.
