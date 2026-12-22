#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
dst=outputs/sprint18
mkdir -p "$dst"
run_experiment() {
    local label="$1"
    local script="$2"
    shift 2
    .venv/bin/python -Bu "experiments/sprint18/$script" "$@" >"$dst/$label.log" 2>&1 || { cat "$dst/$label.log"; exit 1; }
    tail -n 2 "$dst/$label.log"
}
case "${1:---check}" in
    --fresh)
        if [[ -e "$dst/freeze.json" ]]; then
            echo 'Use a project copy without outputs/sprint18 for fresh selection.'
            exit 1
        fi
        run_experiment news_dev news18.py
        run_experiment train learn18.py
        run_experiment history history18.py
        run_experiment freeze run18.py --freeze
        run_experiment news_test news18.py --test
        run_experiment test run18.py --test
        ;;
    --replay)
        run_experiment news_test news18.py --test
        run_experiment test run18.py --test
        ;;
    --check) ;;
    *) echo 'Use --fresh, --replay or --check'; exit 2 ;;
esac
run_experiment audit audit18.py
run_experiment diagnostics diagnostics.py
run_experiment sensitivity sensitivity.py
export MPLCONFIGDIR="$PWD/.build/sprint18/matplotlib"
export XDG_CACHE_HOME="$PWD/.build/sprint18/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
run_experiment chart chart.py
.venv/bin/python -B -m unittest discover -s tests -v >"$dst/unit.log" 2>&1
tail -n 5 "$dst/unit.log"
