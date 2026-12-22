#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${PYTHON:-.venv/bin/python}"
work=experiments/sprint11
out=outputs/sprint11
mkdir -p "$out"
stage() {
    "$py" -Bu "$work/$1.py" "${@:2}"
}
mode="${1:---check}"
case "$mode" in
    --rebuild|--from-scores|--check) ;;
    *) echo 'Use --rebuild, --from-scores or --check' >&2; exit 2 ;;
esac
"$py" -B -m unittest discover -s tests -v
if [[ "$mode" == --rebuild ]]; then
    stage signals | tee "$out/train.log"
fi
if [[ "$mode" != --check ]]; then
    stage model | tee "$out/validation.log"
    if [[ "$mode" == --rebuild ]]; then
        stage signals --test | tee "$out/build.log"
    fi
    stage model --test | tee "$out/test.log"
fi
stage verify | tee "$out/verify.log"
stage analysis | tee "$out/analysis.log"
stage plot
