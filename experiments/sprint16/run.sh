#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
run_experiment() {
    local label="$1"
    local script="$2"
    shift 2
    .venv/bin/python -Bu "experiments/sprint16/$script" "$@" >"outputs/sprint16/$label.log" 2>&1 || { cat "outputs/sprint16/$label.log"; exit 1; }
    tail -n 3 "outputs/sprint16/$label.log"
}
mkdir -p outputs/sprint16
case "${1:---check}" in
    --fresh)
        if [[ -e outputs/sprint16/freeze.json || -e outputs/sprint16/filter_lock.json ]]; then
            echo 'Keep existing decisions. Use a project copy without outputs/sprint16 for fresh selection.'
            exit 1
        fi
        run_experiment selection screen.py --freeze
        run_experiment replay replay16.py
        run_experiment filter_history filter16.py
        run_experiment filter_test filter16.py --test
        ;;
    --replay)
        run_experiment replay replay16.py
        run_experiment filter_test filter16.py --test
        ;;
    --check) ;;
    *) echo 'Use --fresh, --replay or --check'; exit 2 ;;
esac
run_experiment audit audit16.py
run_experiment chart chart.py
.venv/bin/python -B -m unittest discover -s tests -v >outputs/sprint16/unit.log 2>&1
tail -n 5 outputs/sprint16/unit.log
