# Contributing

Use [the reproduction guide](docs/reproduction.md) to set up a virtual environment. Run the following before proposing a change.

```bash
python3 scripts/check_results.py
.venv/bin/python -m unittest discover -s tests -v
```

For new features, specify their earliest observable time and provide a synthetic regression test. Keep daily forecasts independent of future trade flags. Record fixed and rolling results separately and distinguish locked hypotheses from observations made after scoring.

Do not attach course files, article text, per-stock predictions, private identifiers, training snapshots or credentials to a commit or issue. Use generated examples for bug reports. Preserve the published result snapshot when documenting a new run.
