#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${PYTHON:-.venv/bin/python}"
step() {
    "$py" -Bu "experiments/sprint12/$1.py" "${@:2}"
}
case "${1:---check}" in
  --check) ;;
  --from-scores|--rebuild)
    if [[ "$1" == --rebuild ]]; then step peers; fi
    step blend
    if [[ "$1" == --rebuild ]]; then step peers --test; fi
    step blend --test
    step stable
    step stable --test
    if [[ "$1" == --rebuild ]]; then step headlines; fi
    step text_model
    if [[ "$1" == --rebuild ]]; then step headlines --test; fi
    step text_model --test ;;
  *) echo 'Use --check, --from-scores or --rebuild' >&2; exit 2 ;;
esac
"$py" -B -m unittest discover -s tests -v
step verify
