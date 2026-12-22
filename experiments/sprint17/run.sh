#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
dst=outputs/sprint17
mkdir -p "$dst"
run_experiment() {
    local label="$1"
    local script="$2"
    shift 2
    .venv/bin/python -Bu "experiments/sprint17/$script" "$@" >"$dst/$label.log" 2>&1 || { cat "$dst/$label.log"; exit 1; }
    tail -n 3 "$dst/$label.log"
}
case "${1:---check}" in
    --fresh)
        if [[ -e "$dst/freeze.json" || -e "$dst/amplitude_lock_v1.json" ]]; then
            echo 'Use a project copy without outputs/sprint17 for fresh selection.'
            exit 1
        fi
        run_experiment train net17.py
        run_experiment freeze experiment.py --freeze
        run_experiment test experiment.py --test
        run_experiment forward forward.py
        run_experiment amplitude_lock_v1 extra.py --freeze
        run_experiment amplitude extra.py --test
        ;;
    --replay)
        run_experiment test experiment.py --test
        run_experiment forward forward.py
        run_experiment amplitude extra.py --test
        ;;
    --check) ;;
    *) echo 'Use --fresh, --replay or --check'; exit 2 ;;
esac
run_experiment audit audit17.py
run_experiment amplitude_check extra.py --check
export MPLCONFIGDIR="$PWD/.build/sprint17/matplotlib"
export XDG_CACHE_HOME="$PWD/.build/sprint17/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
run_experiment chart chart.py
.venv/bin/python -B -m unittest discover -s tests -v >"$dst/unit.log" 2>&1
tail -n 5 "$dst/unit.log"
