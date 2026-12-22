#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${PYTHON:-.venv/bin/python}"
work=experiments/sprint13
out=outputs/sprint13
mkdir -p "$out"
stage() {
    "$py" -Bu "$work/$1.py" "${@:2}"
}
mode="${1:---check}"
case "$mode" in
    --check|--from-weights|--rebuild) ;;
    *) echo 'Use --check, --from-weights or --rebuild' >&2; exit 2 ;;
esac
"$py" -B -m unittest discover -s tests -v
if [[ "$mode" == --rebuild ]]; then
    stage engine
    stage experts
    stage multitask
    stage distribution
fi
if [[ "$mode" != --check ]]; then
    stage scores
    stage build
    stage evaluation
    stage build --test
    stage evaluation --test
fi
stage check | tee "$out/checks.log"
MPLBACKEND=Agg stage chart
