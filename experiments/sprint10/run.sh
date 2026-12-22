#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin="${PYTHON:-.venv/bin/python}"
work=experiments/sprint10
mode="${1:---rebuild}"
case "$mode" in
    --rebuild|--from-scores|--check) ;;
    *) echo "Use --rebuild, --from-scores or --check" >&2; exit 2 ;;
esac
"$python_bin" -B -m unittest discover -s tests -v
run_stage() {
    "$python_bin" -Bu "$work/$1.py" "${@:2}"
}
if [[ "$mode" == --rebuild ]]; then
    run_stage protocol
    run_stage features
fi
if [[ "$mode" != --check ]]; then
    run_stage study
    if [[ "$mode" == --rebuild ]]; then
        run_stage features --test
    fi
    run_stage study --test
    run_stage shrink_control
    run_stage diagnose
    run_stage intervals
fi
run_stage check
run_stage check_features
