#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
step() {
    local name="$1"
    local script="$2"
    shift 2
    .venv/bin/python -Bu "experiments/sprint15/$script" "$@" >"outputs/sprint15/$name.log" 2>&1 || { cat "outputs/sprint15/$name.log"; exit 1; }
    tail -n 3 "outputs/sprint15/$name.log"
}
mkdir -p outputs/sprint15
case "${1:---check}" in
    --fresh)
        if [[ -f outputs/sprint15/freeze.json || -f outputs/sprint15/oneway.json ]]; then
            echo 'Use a project copy without outputs/sprint15 for a fresh selection. Existing decisions preserved.'
            exit 1
        fi
        step freeze study15.py --freeze
        step replay replay.py
        step oneway_history oneway.py
        step oneway_test oneway.py --test
        ;;
    --replay)
        step replay replay.py
        step oneway_test oneway.py --test
        ;;
    --check) ;;
    *) echo 'Expected --check, --replay, or --fresh'; exit 2 ;;
esac
step audit audit.py
step plot plot.py
.venv/bin/python -B -m unittest discover -s tests -v >outputs/sprint15/unit.log 2>&1
tail -n 5 outputs/sprint15/unit.log
