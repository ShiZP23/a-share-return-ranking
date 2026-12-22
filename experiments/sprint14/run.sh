#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
work=experiments/sprint14
logs=outputs/sprint14
mkdir -p "$logs"
run_step() {
    local log="$1"
    local script="$2"
    shift 2
    .venv/bin/python -Bu "$work/$script" "$@" >"$logs/$log.log" 2>&1 || { cat "$logs/$log.log"; exit 1; }
    tail -n 8 "$logs/$log.log"
}
case "${1:---check}" in
  --all)
    run_step dev articles.py
    run_step fit2 signals.py
    run_step validation2 contest.py
    ;;
  --test|--check) ;;
  *) echo "Use --all, --test, or --check"; exit 2 ;;
esac
if [[ "${1:---check}" != --check ]]; then
    run_step test_articles articles.py --test
    run_step test_fit signals.py --test
    run_step test_eval contest.py --test
    run_step control_history placebo.py
    run_step control_test placebo.py --test
    run_step transfer_history transfer.py
    run_step transfer_test transfer.py --test
fi
run_step check check.py
run_step diagnostics diagnostics.py
.venv/bin/python -B -m unittest discover -s tests -v >"$logs/unit.log" 2>&1
tail -n 5 "$logs/unit.log"
