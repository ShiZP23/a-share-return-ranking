#!/usr/bin/env bash
# Build the baseline artifacts consumed by the historical experimental stages.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-.venv/bin/python}"
case "${1:-}" in
  ""|--from-scores) ;;
  *) echo "Usage: ./reproduce.sh [--from-scores]" >&2; exit 2 ;;
esac
for part in train val test; do
  for name in prices.csv news.parquet; do
    if [[ ! -r "../splits/$part/$name" ]]; then
      echo "Missing ../splits/$part/$name. See docs/reproduction.md for the data layout." >&2
      exit 1
    fi
  done
done
"$python_bin" -m unittest discover -s tests -v
if [[ "${1:-}" != "--from-scores" ]]; then
  "$python_bin" -u scripts/12_retrain.py
  "$python_bin" -u scripts/10_wf_grand_push.py
  "$python_bin" -u scripts/13_retrieval_banks.py
fi
"$python_bin" -u scripts/11_dual_retrieval_and_mechanisms.py
"$python_bin" -u scripts/14_verify.py
"$python_bin" -u scripts/15_report.py
