#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
dst=outputs/sprint19
mkdir -p "$dst"
run_experiment() {
    local label="$1"
    local script="$2"
    shift 2
    .venv/bin/python -Bu "experiments/sprint19/$script" "$@" >"$dst/$label.log" 2>&1 || { cat "$dst/$label.log"; exit 1; }
    tail -n 2 "$dst/$label.log"
}
case "${1:---check}" in
    --fresh)
        if [[ -e "$dst/freeze.json" ]]; then
            echo 'Use a project copy without outputs/sprint19 for fresh selection.'
            exit 1
        fi
        run_experiment train law19.py
        run_experiment monitor monitor.py
        run_experiment search mix.py
        run_experiment history defend19.py
        run_experiment freeze run19.py --freeze
        run_experiment test run19.py --test
        ;;
    --replay)
        run_experiment test run19.py --test
        ;;
    --check) ;;
    *) echo 'Use --fresh, --replay or --check'; exit 2 ;;
esac
run_experiment audit audit19.py
run_experiment diagnostics diagnose19.py
export MPLCONFIGDIR="$PWD/.build/sprint19/matplotlib"
export XDG_CACHE_HOME="$PWD/.build/sprint19/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
run_experiment chart chart.py
.venv/bin/python -B -m unittest discover -s tests -v >"$dst/unit.log" 2>&1
tail -n 5 "$dst/unit.log"
